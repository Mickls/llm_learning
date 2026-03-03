# 阶段项目：本地领域模型

## 1. 项目目标

构建一个可在本地离线运行的领域问答助手，整合本阶段所学的所有知识：

- 硬件评估与模型选型
- 本地推理框架部署
- 量化技术应用
- LoRA 微调实践
- 效果评估与优化

## 2. 项目架构

```
local-domain-model/
├── configs/
│   ├── model_config.yaml        # 模型配置
│   ├── lora_config.yaml         # LoRA 配置
│   └── service_config.yaml      # 服务配置
├── data/
│   ├── raw/                     # 原始数据
│   ├── processed/               # 处理后数据
│   │   ├── train.jsonl
│   │   └── eval.jsonl
│   └── test/                    # 测试数据
├── models/
│   └── (模型文件)
├── outputs/
│   └── lora_finetune/
│       └── adapter/             # 微调后的 adapter
├── scripts/
│   ├── check_hardware.py        # 硬件检测
│   ├── build_dataset.py         # 数据构建
│   ├── finetune_lora.py         # 微调脚本
│   ├── evaluate.py              # 评估脚本
│   └── start_service.py         # 启动服务
├── docs/
│   ├── deployment_guide.md      # 部署文档
│   ├── finetune_log.md          # 微调日志
│   └── evaluation_report.md     # 评估报告
└── README.md                    # 项目说明
```

## 3. 项目步骤

### 步骤 1：硬件评估与模型选型

**输入**：本地 macOS 环境

**输出**：硬件评估报告和模型选型决策

**关键命令**：

```bash
# 运行硬件检测
python scripts/check_hardware.py > docs/hardware_report.txt

# 查看报告
cat docs/hardware_report.txt
```

**验收标准**：
- 报告包含完整的硬件信息
- 有明确的模型选型建议

### 步骤 2：部署本地推理服务

**输入**：选定的模型

**输出**：可访问的本地推理服务

**关键命令**：

```bash
# 方法 1: 使用 Ollama
ollama pull qwen2.5:1.5b
ollama serve &

# 方法 2: 使用 llama.cpp
llama-server -m models/qwen2.5-1.5b-q4km.gguf --port 8080 --metal

# 验证服务
curl http://localhost:11434/api/tags
curl http://localhost:8080/health
```

**验收标准**：
- 服务正常运行
- API 可正常调用

### 步骤 3：构建领域数据集

**输入**：领域知识和数据源

**输出**：训练和验证数据集

**示例脚本** `scripts/build_domain_dataset.py`：

```python
#!/usr/bin/env python3
"""
领域数据集构建脚本
以机器学习基础概念为例
"""

import json
import random
from pathlib import Path
from typing import List, Dict


# 机器学习领域知识库
KNOWLEDGE_BASE = {
    "概念解释": [
        {
            "term": "监督学习",
            "definition": "使用标记数据训练模型，学习输入到输出的映射关系。",
            "examples": ["分类任务", "回归任务", "图像识别"]
        },
        {
            "term": "无监督学习",
            "definition": "从未标记数据中发现隐藏的模式和结构。",
            "examples": ["聚类", "降维", "异常检测"]
        },
        {
            "term": "过拟合",
            "definition": "模型在训练数据上表现过好，但在新数据上泛化能力差。",
            "examples": ["训练误差很小但验证误差大", "模型过于复杂"]
        },
        {
            "term": "正则化",
            "definition": "通过添加约束来防止模型过拟合的技术。",
            "examples": ["L1正则化", "L2正则化", "Dropout"]
        },
        {
            "term": "梯度下降",
            "definition": "沿着损失函数梯度的反方向更新参数，以最小化损失。",
            "examples": ["批量梯度下降", "随机梯度下降", "小批量梯度下降"]
        }
    ],
    "方法比较": [
        {
            "pair": ("CNN", "RNN"),
            "comparison": "CNN适合处理具有空间结构的数据，RNN适合处理序列数据。"
        },
        {
            "pair": ("BERT", "GPT"),
            "comparison": "BERT是双向编码器，适合理解任务；GPT是单向解码器，适合生成任务。"
        },
        {
            "pair": ("L1正则化", "L2正则化"),
            "comparison": "L1正则化产生稀疏解，L2正则化使参数均匀变小。"
        }
    ],
    "问题解决": [
        {
            "problem": "过拟合",
            "solutions": ["增加数据量", "使用正则化", "简化模型结构", "早停法"]
        },
        {
            "problem": "梯度消失",
            "solutions": ["使用ReLU激活函数", "残差连接", "批量归一化"]
        },
        {
            "problem": "训练速度慢",
            "solutions": ["增大batch size", "使用混合精度训练", "优化数据加载"]
        }
    ]
}


def generate_instruction_samples(knowledge_base: Dict, num_samples: int = 200) -> List[Dict]:
    """生成指令样本"""
    samples = []

    # 概念解释类
    for concept in knowledge_base["概念解释"]:
        term = concept["term"]
        definition = concept["definition"]
        examples = concept["examples"]

        # 基础解释
        samples.append({
            "instruction": f"请解释什么是{term}。",
            "input": "",
            "output": f"{term}是指{definition}常见的应用场景包括：{', '.join(examples)}。"
        })

        # 带示例的解释
        samples.append({
            "instruction": f"请详细解释{term}的概念，并举例说明。",
            "input": "",
            "output": f"{term}是机器学习中的一个重要概念。\n\n定义：{definition}\n\n应用示例：\n" +
                     "\n".join([f"- {ex}" for ex in examples])
        })

    # 方法比较类
    for comparison in knowledge_base["方法比较"]:
        a, b = comparison["pair"]
        cmp_text = comparison["comparison"]

        samples.append({
            "instruction": f"比较{a}和{b}的区别。",
            "input": "",
            "output": f"{a}和{b}的主要区别：\n\n{cmp_text}"
        })

        samples.append({
            "instruction": f"{a}和{b}有什么不同？分别在什么场景使用？",
            "input": "",
            "output": f"{a}和{b}各有特点：\n\n{cmp_text}\n\n选择建议：根据具体任务特点选择合适的方法。"
        })

    # 问题解决类
    for solution in knowledge_base["问题解决"]:
        problem = solution["problem"]
        solutions = solution["solutions"]

        samples.append({
            "instruction": f"如何解决{problem}问题？",
            "input": "",
            "output": f"解决{problem}问题的常用方法包括：\n" +
                     "\n".join([f"{i+1}. {s}" for i, s in enumerate(solutions)])
        })

    # 扩展到目标数量
    while len(samples) < num_samples:
        # 随机组合生成新样本
        concept = random.choice(knowledge_base["概念解释"])
        term = concept["term"]

        samples.append({
            "instruction": f"用简单的话解释{term}。",
            "input": "",
            "output": f"{term}可以简单理解为：{concept['definition']}"
        })

    return samples[:num_samples]


def split_and_save(samples: List[Dict], output_dir: str, train_ratio: float = 0.8):
    """划分并保存数据集"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    random.shuffle(samples)
    split_point = int(len(samples) * train_ratio)

    train_data = samples[:split_point]
    eval_data = samples[split_point:]

    # 保存训练集
    with open(output_path / "train.jsonl", "w", encoding="utf-8") as f:
        for sample in train_data:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    # 保存验证集
    with open(output_path / "eval.jsonl", "w", encoding="utf-8") as f:
        for sample in eval_data:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"[数据集构建完成]")
    print(f"  训练样本: {len(train_data)}")
    print(f"  验证样本: {len(eval_data)}")
    print(f"  输出目录: {output_path}")


def main():
    print("=" * 60)
    print("机器学习领域数据集构建")
    print("=" * 60)

    samples = generate_instruction_samples(KNOWLEDGE_BASE, num_samples=200)
    split_and_save(samples, "data/processed")


if __name__ == "__main__":
    main()
```

执行数据构建：

```bash
python scripts/build_domain_dataset.py
```

### 步骤 4：执行 LoRA 微调

**输入**：训练数据和配置文件

**输出**：微调后的 adapter 权重

**关键命令**：

```bash
# 执行微调
python scripts/finetune_lora.py --config configs/lora_config.yaml

# 查看训练日志
tail -f outputs/lora_finetune/training.log
```

**验收标准**：
- 训练成功完成
- Adapter 权重正确保存

### 步骤 5：效果评估

**输入**：测试数据和微调模型

**输出**：评估报告

**关键命令**：

```bash
# 运行评估
python scripts/evaluate.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --adapter outputs/lora_finetune/adapter \
    --test-file data/test/test.jsonl \
    --output docs/evaluation_report.md
```

### 步骤 6：部署本地服务

**输入**：微调后的模型

**输出**：可访问的本地服务

创建 `scripts/start_local_service.py`：

```python
#!/usr/bin/env python3
"""
本地领域模型服务启动脚本
"""

import os
import sys
import json
import argparse
from pathlib import Path

import torch
from flask import Flask, request, jsonify
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


app = Flask(__name__)

# 全局模型变量
model = None
tokenizer = None


def load_model(base_model: str, adapter_path: str = None):
    """加载模型"""
    global model, tokenizer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[加载模型] 设备: {device}")

    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 加载模型
    torch_dtype = torch.float16 if device != "cpu" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch_dtype,
        device_map=device,
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )

    # 加载 adapter
    if adapter_path and Path(adapter_path).exists():
        print(f"[加载 Adapter] {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    print("[模型加载完成]")


@app.route("/health", methods=["GET"])
def health():
    """健康检查"""
    return jsonify({"status": "healthy", "model_loaded": model is not None})


@app.route("/generate", methods=["POST"])
def generate():
    """生成接口"""
    data = request.get_json()
    prompt = data.get("prompt", "")
    max_tokens = data.get("max_tokens", 256)

    if not prompt:
        return jsonify({"error": "prompt is required"}), 400

    # 构建输入
    full_prompt = f"### 指令:\n{prompt}\n\n### 回答:\n"
    inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)

    # 生成
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # 提取回答
    if "### 回答:" in generated:
        answer = generated.split("### 回答:")[-1].strip()
    else:
        answer = generated

    return jsonify({
        "prompt": prompt,
        "response": answer
    })


@app.route("/chat", methods=["POST"])
def chat():
    """聊天接口"""
    data = request.get_json()
    messages = data.get("messages", [])
    max_tokens = data.get("max_tokens", 256)

    if not messages:
        return jsonify({"error": "messages is required"}), 400

    # 构建提示词
    prompt_parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "user":
            prompt_parts.append(f"用户: {content}")
        elif role == "assistant":
            prompt_parts.append(f"助手: {content}")

    prompt = "\n".join(prompt_parts) + "\n助手:"

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # 提取回答
    if "助手:" in generated:
        answer = generated.split("助手:")[-1].strip()
    else:
        answer = generated

    return jsonify({
        "response": answer,
        "model": "local-domain-model"
    })


def main():
    parser = argparse.ArgumentParser(description="启动本地领域模型服务")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", default=None, help="LoRA adapter 路径")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    # 加载模型
    load_model(args.base_model, args.adapter)

    # 启动服务
    print(f"\n[服务启动] http://{args.host}:{args.port}")
    print(f"  健康检查: GET /health")
    print(f"  生成接口: POST /generate")
    print(f"  聊天接口: POST /chat")

    app.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
```

启动服务：

```bash
# 安装 Flask
pip install flask

# 启动服务
python scripts/start_local_service.py \
    --base-model Qwen/Qwen2.5-1.5B-Instruct \
    --adapter outputs/lora_finetune/adapter \
    --port 5000

# 测试服务
curl http://localhost:5000/health
curl -X POST http://localhost:5000/generate \
    -H "Content-Type: application/json" \
    -d '{"prompt": "什么是监督学习？", "max_tokens": 100}'
```

## 4. 完整运行流程

```bash
# 1. 检查硬件
python scripts/check_hardware.py > docs/hardware_report.txt

# 2. 准备数据
python scripts/build_domain_dataset.py

# 3. 执行微调
python scripts/finetune_lora.py --config configs/lora_config.yaml

# 4. 评估效果
python scripts/evaluate.py \
    --adapter outputs/lora_finetune/adapter \
    --output docs/evaluation_report.md

# 5. 启动服务
python scripts/start_local_service.py \
    --adapter outputs/lora_finetune/adapter

# 6. 测试服务
python scripts/demo_query.py --q "解释过拟合的概念"
```

## 5. 演示脚本

创建 `scripts/demo_query.py`：

```python
#!/usr/bin/env python3
"""
演示查询脚本
"""

import argparse
import requests
import json


def query_service(question: str, endpoint: str = "http://localhost:5000"):
    """查询本地服务"""
    response = requests.post(
        f"{endpoint}/generate",
        json={"prompt": question, "max_tokens": 256}
    )
    return response.json()


def main():
    parser = argparse.ArgumentParser(description="查询本地领域模型")
    parser.add_argument("--q", required=True, help="问题")
    parser.add_argument("--endpoint", default="http://localhost:5000")
    args = parser.parse_args()

    print(f"[问题] {args.q}")
    print("-" * 40)

    result = query_service(args.q, args.endpoint)

    if "response" in result:
        print(f"[回答]\n{result['response']}")
    else:
        print(f"[错误] {result}")

    print("-" * 40)


if __name__ == "__main__":
    main()
```

## 6. 验收标准

| 验收项 | 标准 | 证据 |
|--------|------|------|
| 硬件评估 | 有完整的硬件报告 | `docs/hardware_report.txt` |
| 数据构建 | 数据格式正确、质量合格 | `data/processed/` 目录 |
| 微调完成 | Adapter 权重正确保存 | `outputs/lora_finetune/adapter/` |
| 效果提升 | 微调后指标有提升 | `docs/evaluation_report.md` |
| 服务可用 | API 可正常调用 | 测试脚本输出 |

## 7. 提交物清单

完成项目后，提交以下文件：

1. **部署文档** `docs/deployment_guide.md`
   - 环境配置说明
   - 安装步骤
   - 启动命令

2. **微调脚本** `scripts/finetune_lora.py`
   - 完整的训练代码
   - 可复现的配置

3. **评估报告** `docs/evaluation_report.md`
   - 基座模型 vs 微调模型对比
   - 量化提升数据
   - 问题与改进建议

4. **演示记录**
   - 服务启动截图或日志
   - 查询测试结果

## 8. 常见问题

### Q1: 内存不足怎么办？

```bash
# 方案 1: 使用更小的模型
--base-model Qwen/Qwen2.5-0.5B-Instruct

# 方案 2: 减小 batch size
# 在配置文件中设置:
per_device_train_batch_size: 1
gradient_accumulation_steps: 8

# 方案 3: 减小序列长度
max_length: 256
```

### Q2: 训练速度太慢？

```bash
# 使用更小的模型
--base-model Qwen/Qwen2.5-0.5B-Instruct

# 减少训练轮数
num_train_epochs: 1

# 减少数据量
# 只取前 100 条样本训练
```

### Q3: 微调效果不明显？

检查以下方面：
1. 数据质量是否合格
2. 学习率是否合适
3. 训练是否充分
4. 评估方法是否正确

### Q4: 服务启动失败？

```bash
# 检查端口占用
lsof -i :5000

# 检查模型路径
ls outputs/lora_finetune/adapter/

# 检查依赖
pip install flask torch transformers peft
```

## 9. 小结

通过本项目，你已经：

1. 评估了本地硬件资源并选择合适的模型
2. 部署了本地推理服务
3. 构建了领域特定的微调数据集
4. 完成了 LoRA 微调
5. 评估了微调效果
6. 部署了完整的本地领域服务

这些技能将帮助你在本地环境中进行模型部署和微调实践。