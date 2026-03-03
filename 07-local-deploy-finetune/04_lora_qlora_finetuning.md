# LoRA / QLoRA 微调

## 1. 学习目标

- 理解 LoRA 和 QLoRA 的原理和优势
- 掌握参数高效微调的基本流程
- 能够使用 LoRA 在 macOS MPS 环境下进行模型微调
- 完成一次有效的微调实验

## 2. 核心概念

### 2.1 为什么需要参数高效微调？

全量微调的挑战：
- **资源需求大**：7B 模型全量微调需要 ~100GB+ 显存
- **存储成本高**：每次微调都保存完整模型
- **训练时间长**：更新所有参数效率低

参数高效微调 (PEFT) 的优势：
- **资源需求低**：LoRA 微调 7B 模型仅需 ~16GB 内存
- **存储成本低**：只保存 adapter 权重 (~100MB)
- **训练速度快**：仅更新少量参数
- **易于切换**：一个基座模型 + 多个 adapter

### 2.2 LoRA 原理

LoRA (Low-Rank Adaptation) 核心思想：

```
原始权重矩阵: W (d × d)
LoRA 分解: W' = W + BA

其中:
- B: d × r 矩阵
- A: r × d 矩阵
- r: 秩 (rank), 通常远小于 d

参数量对比:
- 全量: d × d
- LoRA: 2 × d × r (当 r << d 时, 大幅减少)
```

示意图：

```
输入 x ──┬──> W ──> 输出
         │
         └──> A ──> B ──> (+) ──> 输出'
                  │
                  └── LoRA adapter (可训练)
```

### 2.3 QLoRA 原理

QLoRA (Quantized LoRA) 在 LoRA 基础上增加了量化：

```
QLoRA 优化:
1. 基座模型 4-bit 量化 (NF4)
2. 双重量化 (Double Quantization)
3. 分页优化器 (Paged Optimizers)

内存对比:
- 全量微调: ~100GB (7B 模型)
- LoRA: ~16GB
- QLoRA: ~6GB
```

### 2.4 关键参数说明

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| r (rank) | LoRA 秩 | 8, 16, 32, 64 |
| alpha | 缩放因子 | 通常为 2×r |
| target_modules | 目标层 | q_proj, v_proj, k_proj, o_proj |
| dropout | Dropout 率 | 0.05 - 0.1 |
| lora_bias | 是否训练 bias | "none" |

## 3. 环境准备

### 3.1 安装依赖

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate

# 安装核心依赖
pip install torch torchvision
pip install transformers datasets accelerate
pip install peft bitsandbytes
pip install scikit-learn

# 验证安装
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
python -c "import peft; print(f'PEFT: {peft.__version__}')"

# 检查 MPS 支持
python -c "import torch; print(f'MPS available: {torch.backends.mps.is_available()}')"
```

### 3.2 配置文件准备

创建 `configs/lora.yaml`：

```yaml
# LoRA 微调配置
# 适用于 macOS MPS 环境

# 模型配置
model:
  name: "Qwen/Qwen2.5-1.5B-Instruct"  # 基座模型
  use_quantization: false  # MPS 环境下 QLoRA 支持有限，建议使用标准 LoRA

# LoRA 配置
lora:
  r: 16                      # LoRA 秩
  lora_alpha: 32             # 缩放因子
  lora_dropout: 0.05         # Dropout 率
  target_modules:             # 目标模块
    - "q_proj"
    - "k_proj"
    - "v_proj"
    - "o_proj"
  bias: "none"               # 不训练 bias

# 训练配置
training:
  output_dir: "./outputs/lora_finetune"
  num_train_epochs: 3
  per_device_train_batch_size: 2
  per_device_eval_batch_size: 2
  gradient_accumulation_steps: 4
  learning_rate: 2e-4
  weight_decay: 0.01
  warmup_ratio: 0.1
  logging_steps: 10
  save_steps: 100
  eval_steps: 100
  max_grad_norm: 1.0

# 数据配置
data:
  train_file: "./data/train.jsonl"
  eval_file: "./data/eval.jsonl"
  max_length: 512

# MPS 配置
device:
  use_mps: true
  mps_fallback_to_cpu: true
```

## 4. 微调脚本

### 4.1 数据准备脚本

创建 `scripts/build_finetune_dataset.py`：

```python
#!/usr/bin/env python3
"""
微调数据集构建脚本
"""

import json
import random
from pathlib import Path
from typing import List, Dict


def create_sample_dataset(output_dir: str = "data", num_samples: int = 100):
    """
    创建示例微调数据集

    Args:
        output_dir: 输出目录
        num_samples: 样本数量
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 示例指令数据
    templates = [
        {
            "instruction": "解释以下技术概念：{concept}",
            "concepts": ["机器学习", "深度学习", "神经网络", "自然语言处理", "计算机视觉"]
        },
        {
            "instruction": "比较 {a} 和 {b} 的区别",
            "pairs": [
                ("监督学习", "无监督学习"),
                ("分类", "回归"),
                ("CNN", "RNN"),
                ("BERT", "GPT"),
            ]
        },
        {
            "instruction": "什么是 {term}？请举例说明。",
            "terms": ["过拟合", "欠拟合", "正则化", "梯度下降", "损失函数"]
        },
        {
            "instruction": "请用简单的话解释 {concept}。",
            "concepts": ["注意力机制", "Transformer", "词嵌入", "微调", "预训练"]
        }
    ]

    # 生成训练数据
    train_data = []
    eval_data = []

    for i in range(num_samples):
        template = random.choice(templates)

        if "concepts" in template:
            concept = random.choice(template["concepts"])
            instruction = template["instruction"].format(concept=concept)
            output = f"关于{concept}的解释：这是一个重要的机器学习概念，在实际应用中发挥着关键作用。"
        elif "pairs" in template:
            pair = random.choice(template["pairs"])
            instruction = template["instruction"].format(a=pair[0], b=pair[1])
            output = f"{pair[0]}和{pair[1]}是两种不同的方法，各有特点和适用场景。"
        elif "terms" in template:
            term = random.choice(template["terms"])
            instruction = template["instruction"].format(term=term)
            output = f"{term}是机器学习中的重要概念。它指的是模型在训练数据上表现过好但在新数据上泛化能力不足的现象。"
        else:
            continue

        sample = {
            "instruction": instruction,
            "input": "",
            "output": output
        }

        # 80% 训练，20% 验证
        if random.random() < 0.8:
            train_data.append(sample)
        else:
            eval_data.append(sample)

    # 保存数据
    train_file = Path(output_dir) / "train.jsonl"
    eval_file = Path(output_dir) / "eval.jsonl"

    with open(train_file, "w", encoding="utf-8") as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(eval_file, "w", encoding="utf-8") as f:
        for item in eval_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[数据集创建完成]")
    print(f"  训练样本: {len(train_data)}")
    print(f"  验证样本: {len(eval_data)}")
    print(f"  训练文件: {train_file}")
    print(f"  验证文件: {eval_file}")

    return train_file, eval_file


def load_dataset(file_path: str) -> List[Dict]:
    """加载 JSONL 数据集"""
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def format_instruction(sample: Dict) -> str:
    """格式化指令样本"""
    instruction = sample["instruction"]
    input_text = sample.get("input", "")
    output = sample["output"]

    if input_text:
        prompt = f"### 指令:\n{instruction}\n\n### 输入:\n{input_text}\n\n### 回答:\n"
    else:
        prompt = f"### 指令:\n{instruction}\n\n### 回答:\n"

    return prompt, output


def validate_dataset(file_path: str) -> Dict:
    """验证数据集格式"""
    data = load_dataset(file_path)

    issues = []
    for i, sample in enumerate(data):
        if "instruction" not in sample:
            issues.append(f"样本 {i}: 缺少 instruction 字段")
        if "output" not in sample:
            issues.append(f"样本 {i}: 缺少 output 字段")

    return {
        "total_samples": len(data),
        "valid_samples": len(data) - len(issues),
        "issues": issues
    }


def main():
    print("=" * 60)
    print("微调数据集构建工具")
    print("=" * 60)

    # 创建示例数据集
    train_file, eval_file = create_sample_dataset(num_samples=200)

    # 验证数据集
    print("\n[验证数据集]")
    train_stats = validate_dataset(train_file)
    eval_stats = validate_dataset(eval_file)

    print(f"  训练集: {train_stats['valid_samples']}/{train_stats['total_samples']} 有效")
    print(f"  验证集: {eval_stats['valid_samples']}/{eval_stats['total_samples']} 有效")

    if train_stats["issues"] or eval_stats["issues"]:
        print("\n[问题]")
        for issue in train_stats["issues"][:5]:
            print(f"  {issue}")

    print("\n" + "=" * 60)
    print("数据集准备完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
```

### 4.2 LoRA 微调脚本

创建 `scripts/finetune_lora.py`：

```python
#!/usr/bin/env python3
"""
LoRA 微调脚本
支持 macOS MPS 环境
"""

import os
import sys
import json
import yaml
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from datasets import Dataset as HFDataset


def load_config(config_path: str) -> Dict:
    """加载配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_device(use_mps: bool = True):
    """获取计算设备"""
    if use_mps and torch.backends.mps.is_available():
        print("[设备] 使用 MPS (Metal Performance Shaders)")
        return "mps"
    elif torch.cuda.is_available():
        print("[设备] 使用 CUDA")
        return "cuda"
    else:
        print("[设备] 使用 CPU")
        return "cpu"


def load_model_and_tokenizer(model_name: str, device: str):
    """加载模型和 tokenizer"""
    print(f"\n[加载模型] {model_name}")

    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="right"
    )

    # 确保有 pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        low_cpu_mem_usage=True,
    )

    # 移动到设备
    model = model.to(device)

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")

    return model, tokenizer


def apply_lora(model, lora_config: Dict):
    """应用 LoRA 配置"""
    print("\n[配置 LoRA]")

    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_config["r"],
        lora_alpha=lora_config["lora_alpha"],
        lora_dropout=lora_config["lora_dropout"],
        target_modules=lora_config["target_modules"],
        bias=lora_config.get("bias", "none"),
    )

    model = get_peft_model(model, config)

    # 打印可训练参数
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  LoRA 秩 (r): {lora_config['r']}")
    print(f"  可训练参数: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")

    return model


class InstructionDataset(Dataset):
    """指令微调数据集"""

    def __init__(self, file_path: str, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = self._load_data(file_path)

    def _load_data(self, file_path: str) -> List[Dict]:
        data = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        return data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]

        # 格式化 prompt
        instruction = sample["instruction"]
        input_text = sample.get("input", "")
        output = sample["output"]

        if input_text:
            prompt = f"### 指令:\n{instruction}\n\n### 输入:\n{input_text}\n\n### 回答:\n"
        else:
            prompt = f"### 指令:\n{instruction}\n\n### 回答:\n"

        full_text = prompt + output

        # Tokenize
        encoding = self.tokenizer(
            full_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # 标签 = input_ids (对于 causal LM)
        labels = encoding["input_ids"].clone()

        # 将 prompt 部分的标签设为 -100 (不计算 loss)
        prompt_encoding = self.tokenizer(
            prompt,
            max_length=self.max_length,
            padding=False,
            truncation=True,
            return_tensors="pt"
        )
        prompt_length = prompt_encoding["input_ids"].shape[1]
        labels[:, :prompt_length] = -100

        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": labels.squeeze()
        }


def train(config_path: str):
    """执行 LoRA 微调"""
    # 加载配置
    config = load_config(config_path)

    print("=" * 60)
    print("LoRA 微调")
    print("=" * 60)

    # 获取设备
    device = get_device(config.get("device", {}).get("use_mps", True))

    # 加载模型
    model, tokenizer = load_model_and_tokenizer(config["model"]["name"], device)

    # 应用 LoRA
    model = apply_lora(model, config["lora"])

    # 准备数据集
    print("\n[加载数据集]")
    train_dataset = InstructionDataset(
        config["data"]["train_file"],
        tokenizer,
        config["data"]["max_length"]
    )
    eval_dataset = InstructionDataset(
        config["data"]["eval_file"],
        tokenizer,
        config["data"]["max_length"]
    )
    print(f"  训练样本: {len(train_dataset)}")
    print(f"  验证样本: {len(eval_dataset)}")

    # 训练参数
    training_args = TrainingArguments(
        output_dir=config["training"]["output_dir"],
        num_train_epochs=config["training"]["num_train_epochs"],
        per_device_train_batch_size=config["training"]["per_device_train_batch_size"],
        per_device_eval_batch_size=config["training"]["per_device_eval_batch_size"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        learning_rate=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        warmup_ratio=config["training"]["warmup_ratio"],
        logging_steps=config["training"]["logging_steps"],
        save_steps=config["training"]["save_steps"],
        eval_steps=config["training"]["eval_steps"],
        max_grad_norm=config["training"]["max_grad_norm"],
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        report_to="none",
        fp16=(device == "cuda"),
        use_cpu=(device == "cpu"),
    )

    # 数据整理器
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True
    )

    # 创建 Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    # 开始训练
    print("\n[开始训练]")
    print(f"  Epochs: {config['training']['num_train_epochs']}")
    print(f"  Batch size: {config['training']['per_device_train_batch_size']}")
    print(f"  Learning rate: {config['training']['learning_rate']}")

    trainer.train()

    # 保存模型
    output_dir = Path(config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存 adapter
    adapter_dir = output_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    print(f"\n[训练完成]")
    print(f"  Adapter 保存至: {adapter_dir}")

    # 保存训练配置
    config_save_path = output_dir / "training_config.json"
    with open(config_save_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    print(f"  配置保存至: {config_save_path}")

    return adapter_dir


def main():
    parser = argparse.ArgumentParser(description="LoRA 微调脚本")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/lora.yaml",
        help="配置文件路径"
    )
    args = parser.parse_args()

    train(args.config)


if __name__ == "__main__":
    main()
```

### 4.3 推理测试脚本

创建 `scripts/test_adapter.py`：

```python
#!/usr/bin/env python3
"""
LoRA Adapter 测试脚本
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import argparse
from pathlib import Path


def load_base_model(model_name: str, device: str = "auto"):
    """加载基座模型"""
    print(f"[加载基座模型] {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        low_cpu_mem_usage=True,
    )

    return model, tokenizer


def load_adapter(model, adapter_path: str):
    """加载 LoRA adapter"""
    print(f"[加载 Adapter] {adapter_path}")

    model = PeftModel.from_pretrained(model, adapter_path)
    return model


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 256):
    """生成文本"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text


def test_adapter(base_model_name: str, adapter_path: str, test_prompts: list):
    """测试 adapter"""
    # 确定设备
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    print(f"[设备] {device}")

    # 加载基座模型
    base_model, tokenizer = load_base_model(base_model_name, device)

    # 加载 adapter
    model = load_adapter(base_model, adapter_path)
    model = model.to(device)
    model.eval()

    print("\n" + "=" * 60)
    print("测试结果")
    print("=" * 60)

    for i, prompt in enumerate(test_prompts):
        print(f"\n[测试 {i+1}]")
        print(f"  输入: {prompt[:100]}...")

        full_prompt = f"### 指令:\n{prompt}\n\n### 回答:\n"
        output = generate(model, tokenizer, full_prompt, max_new_tokens=128)

        # 提取回答部分
        if "### 回答:" in output:
            answer = output.split("### 回答:")[-1].strip()
        else:
            answer = output

        print(f"  输出: {answer[:200]}...")


def compare_models(base_model_name: str, adapter_path: str, test_prompts: list):
    """对比基座模型和微调模型"""
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    # 加载基座模型
    base_model, tokenizer = load_base_model(base_model_name, device)
    base_model = base_model.to(device)
    base_model.eval()

    # 加载微调模型
    finetuned_model = load_adapter(
        AutoModelForCausalLM.from_pretrained(
            base_model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        ),
        adapter_path
    )
    finetuned_model = finetuned_model.to(device)
    finetuned_model.eval()

    print("\n" + "=" * 60)
    print("对比测试")
    print("=" * 60)

    for prompt in test_prompts:
        full_prompt = f"### 指令:\n{prompt}\n\n### 回答:\n"

        print(f"\n[输入] {prompt[:50]}...")

        # 基座模型输出
        base_output = generate(base_model, tokenizer, full_prompt, max_new_tokens=64)
        if "### 回答:" in base_output:
            base_answer = base_output.split("### 回答:")[-1].strip()
        else:
            base_answer = base_output
        print(f"\n[基座模型] {base_answer[:150]}...")

        # 微调模型输出
        finetuned_output = generate(finetuned_model, tokenizer, full_prompt, max_new_tokens=64)
        if "### 回答:" in finetuned_output:
            finetuned_answer = finetuned_output.split("### 回答:")[-1].strip()
        else:
            finetuned_answer = finetuned_output
        print(f"\n[微调模型] {finetuned_answer[:150]}...")

        print("-" * 40)


def main():
    parser = argparse.ArgumentParser(description="LoRA Adapter 测试")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", type=str, required=True, help="Adapter 路径")
    parser.add_argument("--compare", action="store_true", help="对比基座模型")
    args = parser.parse_args()

    test_prompts = [
        "解释什么是机器学习？",
        "比较监督学习和无监督学习的区别。",
        "什么是过拟合？如何避免？"
    ]

    if args.compare:
        compare_models(args.base_model, args.adapter, test_prompts)
    else:
        test_adapter(args.base_model, args.adapter, test_prompts)


if __name__ == "__main__":
    main()
```

## 5. 执行微调

### 5.1 准备数据

```bash
# 创建目录
mkdir -p data configs outputs

# 生成示例数据
python scripts/build_finetune_dataset.py

# 预期输出:
# [数据集创建完成]
#   训练样本: 160
#   验证样本: 40
#   训练文件: data/train.jsonl
#   验证文件: data/eval.jsonl
```

### 5.2 执行训练

```bash
# 创建配置文件
mkdir -p configs
cat > configs/lora.yaml << 'EOF'
model:
  name: "Qwen/Qwen2.5-1.5B-Instruct"
  use_quantization: false

lora:
  r: 16
  lora_alpha: 32
  lora_dropout: 0.05
  target_modules:
    - "q_proj"
    - "k_proj"
    - "v_proj"
    - "o_proj"
  bias: "none"

training:
  output_dir: "./outputs/lora_finetune"
  num_train_epochs: 3
  per_device_train_batch_size: 2
  per_device_eval_batch_size: 2
  gradient_accumulation_steps: 4
  learning_rate: 2e-4
  weight_decay: 0.01
  warmup_ratio: 0.1
  logging_steps: 10
  save_steps: 100
  eval_steps: 100
  max_grad_norm: 1.0

data:
  train_file: "./data/train.jsonl"
  eval_file: "./data/eval.jsonl"
  max_length: 512

device:
  use_mps: true
  mps_fallback_to_cpu: true
EOF

# 执行微调
python scripts/finetune_lora.py --config configs/lora.yaml
```

### 5.3 预期输出

```
============================================================
LoRA 微调
============================================================
[设备] 使用 MPS (Metal Performance Shaders)

[加载模型] Qwen/Qwen2.5-1.5B-Instruct
  总参数量: 1,500,000,000
  可训练参数: 1,500,000,000

[配置 LoRA]
  LoRA 秩 (r): 16
  可训练参数: 4,194,304 (0.28%)

[加载数据集]
  训练样本: 160
  验证样本: 40

[开始训练]
  Epochs: 3
  Batch size: 2
  Learning rate: 0.0002

[训练进度]
  Epoch 1/3: 100%|████████| 60/60 [02:30<00:00, loss=1.234]
  Epoch 2/3: 100%|████████| 60/60 [02:28<00:00, loss=0.876]
  Epoch 3/3: 100%|████████| 60/60 [02:31<00:00, loss=0.543]

[训练完成]
  Adapter 保存至: outputs/lora_finetune/adapter
  配置保存至: outputs/lora_finetune/training_config.json
```

### 5.4 测试 Adapter

```bash
# 查看 adapter 文件
ls -la outputs/lora_finetune/adapter/

# 预期输出:
# adapter_config.json
# adapter_model.safetensors
# tokenizer.json
# tokenizer_config.json

# 测试 adapter
python scripts/test_adapter.py \
    --base-model "Qwen/Qwen2.5-1.5B-Instruct" \
    --adapter "outputs/lora_finetune/adapter" \
    --compare
```

## 6. 验收标准

| 验收项 | 标准 | 验证方法 |
|--------|------|----------|
| 训练完成 | 无错误完成 3 个 epoch | 训练日志 |
| Adapter 保存 | adapter 目录存在且非空 | `ls outputs/lora_finetune/adapter/` |
| 推理正常 | 加载 adapter 后可正常生成 | 测试脚本输出 |
| 效果提升 | 微调后在目标任务上有提升 | 对比测试结果 |

## 7. 作业

### 作业 1：完成一次 LoRA 微调

**输入**：配置文件和训练数据

**输出**：训练报告 `finetune_report.md`

**关键步骤**：
1. 准备训练数据（可使用示例脚本生成）
2. 修改配置参数
3. 执行训练
4. 记录训练过程和结果

**验收标准**：
- 训练成功完成
- Adapter 权重保存正确
- 有训练 loss 曲线或日志

**失败样例说明**：
- 内存不足：减小 batch_size 或 max_length
- 模型下载失败：检查网络或使用镜像
- MPS 不支持：在配置中禁用 MPS

### 作业 2：微调效果对比

**输入**：基座模型和微调后的 adapter

**输出**：对比报告 `comparison_report.md`

**关键步骤**：
1. 准备测试问题
2. 分别用基座模型和微调模型生成回答
3. 对比生成质量
4. 分析差异原因

**验收标准**：
- 有明确的测试问题
- 有基座和微调的对比输出
- 有质量分析结论

## 8. 常见问题

### Q1: MPS 环境下训练报错？

```python
# 方案 1: 禁用 MPS，使用 CPU
# 在配置文件中设置:
device:
  use_mps: false

# 方案 2: 设置环境变量
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
```

### Q2: 内存不足？

```yaml
# 减小以下参数:
training:
  per_device_train_batch_size: 1    # 减小 batch size
  gradient_accumulation_steps: 8   # 增加梯度累积

data:
  max_length: 256                  # 减小序列长度
```

### Q3: 训练 loss 不下降？

```yaml
# 调整学习率:
training:
  learning_rate: 1e-4   # 尝试更小的学习率

# 或增加训练轮数:
training:
  num_train_epochs: 5
```

### Q4: 如何使用自己的数据？

```python
# 数据格式要求 (JSONL):
# {"instruction": "问题", "input": "", "output": "答案"}
# {"instruction": "任务", "input": "上下文", "output": "结果"}

# 确保字段完整
# instruction 和 output 是必需的
# input 是可选的
```

## 9. 小结

本章节介绍了：

1. LoRA 和 QLoRA 的原理和优势
2. 参数高效微调的关键配置
3. macOS MPS 环境下的微调实践
4. Adapter 的保存和加载
5. 微调效果的对比测试

下一章节将介绍微调数据的构建和评估方法。