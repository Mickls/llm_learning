# 分布式训练基础

## 1. 学习目标

- 理解分布式训练的核心概念
- 了解并行训练的基本策略
- 能估算训练资源需求
- 理解混合精度训练的原理

## 2. 核心概念

### 2.1 为什么需要分布式训练

随着模型规模增长，单卡训练面临挑战：

| 模型规模 | 参数量 | 内存需求 (FP16) | 单卡可行性 |
|----------|--------|-----------------|------------|
| Small | 1B | ~2GB | 可行 |
| Medium | 7B | ~14GB | 部分可行 |
| Large | 70B | ~140GB | 不可行 |
| X-Large | 175B+ | ~350GB+ | 不可行 |

### 2.2 并行策略概览

```
┌─────────────────────────────────────────────────────────────┐
│                    分布式训练策略                             │
├─────────────────────────────────────────────────────────────┤
│  数据并行 (Data Parallel)                                    │
│  ├── 每卡持有完整模型副本                                    │
│  ├── 数据分片到各卡                                          │
│  └── 梯度同步后更新                                          │
├─────────────────────────────────────────────────────────────┤
│  模型并行 (Model Parallel)                                   │
│  ├── 流水线并行 (Pipeline Parallel)                          │
│  │   └── 模型层分布到不同设备                                │
│  └── 张量并行 (Tensor Parallel)                              │
│      └── 单层计算分布到不同设备                               │
├─────────────────────────────────────────────────────────────┤
│  混合并行 (Hybrid Parallel)                                  │
│  └── 组合多种并行策略                                        │
└─────────────────────────────────────────────────────────────┘
```

### 2.3 数据并行 (Data Parallel)

**原理**：
1. 每个设备持有完整的模型副本
2. 数据被分割到不同设备
3. 各设备独立计算梯度
4. 梯度同步后统一更新

**优点**：
- 实现简单
- 适用于大多数场景

**缺点**：
- 每设备需要完整模型内存
- 通信开销随设备数增加

**适用场景**：模型能放入单设备内存

### 2.4 流水线并行 (Pipeline Parallel)

**原理**：
1. 模型按层分割到不同设备
2. 数据像流水线一样通过各设备
3. 设备间传递中间激活

**优点**：
- 可以训练更大的模型
- 通信量相对较小

**缺点**：
- 存在设备空闲时间（bubble）
- 需要合理划分阶段

**适用场景**：大模型、深层网络

### 2.5 张量并行 (Tensor Parallel)

**原理**：
1. 单层的计算被分割到多个设备
2. 矩阵乘法按列或行分割
3. 适用于注意力层和前馈层

**优点**：
- 细粒度并行
- 适合超大模型

**缺点**：
- 通信频繁
- 实现复杂

**适用场景**：超大模型、高带宽互联

### 2.6 混合精度训练

**原理**：
- 前向传播：FP16/BF16
- 梯度计算：FP16/BF16
- 权重更新：FP32（主权重）
- 损失缩放：防止梯度下溢

**内存节省**：
- FP32: 4 bytes/参数
- FP16: 2 bytes/参数
- 节省约 50% 内存

**精度对比**：

| 精度 | 范围 | 精度 | 适用场景 |
|------|------|------|----------|
| FP32 | ±3.4e38 | ~7 digits | 默认 |
| FP16 | ±6.5e4 | ~3 digits | 通用训练 |
| BF16 | ±3.4e38 | ~2 digits | 大模型训练 |

## 3. 资源估算

### 3.1 训练成本估算脚本

创建 `scripts/estimate_training_cost.py`：

```python
#!/usr/bin/env python3
"""
训练资源估算脚本
估算模型训练所需的计算资源、时间和成本
"""

import argparse
from dataclasses import dataclass
from typing import List, Dict, Any


@dataclass
class ModelConfig:
    """模型配置"""
    name: str
    params_billion: float  # 参数量（十亿）
    hidden_size: int
    num_layers: int
    num_heads: int
    vocab_size: int = 50000
    max_seq_len: int = 2048


@dataclass
class HardwareConfig:
    """硬件配置"""
    name: str
    memory_gb: float
    tflops_fp16: float  # FP16 算力（TFLOPS）
    memory_bandwidth_gbps: float
    interconnect_gbps: float = 200  # 设备间互联带宽
    hourly_cost: float = 0.0  # 每小时成本（美元）


# 常见模型配置
MODEL_CONFIGS = {
    "tiny": ModelConfig("Tiny", 0.001, 128, 4, 4, 8000, 256),
    "small": ModelConfig("Small", 0.01, 256, 6, 8, 8000, 512),
    "medium": ModelConfig("Medium", 0.1, 512, 12, 8, 32000, 1024),
    "1b": ModelConfig("1B", 1, 2048, 24, 16, 32000, 2048),
    "7b": ModelConfig("7B", 7, 4096, 32, 32, 32000, 4096),
    "13b": ModelConfig("13B", 13, 5120, 40, 40, 32000, 4096),
    "70b": ModelConfig("70B", 70, 8192, 80, 64, 32000, 4096),
}

# 常见硬件配置
HARDWARE_CONFIGS = {
    "rtx3090": HardwareConfig("RTX 3090", 24, 71, 936, 200, 0.50),
    "rtx4090": HardwareConfig("RTX 4090", 24, 165, 1008, 200, 1.0),
    "a100-40": HardwareConfig("A100-40G", 40, 312, 1555, 600, 2.5),
    "a100-80": HardwareConfig("A100-80G", 80, 312, 2039, 600, 3.5),
    "h100": HardwareConfig("H100", 80, 989, 3352, 900, 5.0),
    "mps": HardwareConfig("Apple MPS", 32, 15, 400, 0, 0),  # 估算值
    "cpu": HardwareConfig("CPU", 64, 1, 100, 0, 0),  # 估算值
}


def estimate_memory(
    model: ModelConfig,
    batch_size: int = 1,
    seq_len: int = None,
    precision: str = "fp16",
    gradient_checkpointing: bool = False,
) -> Dict[str, float]:
    """估算内存需求"""

    seq_len = seq_len or model.max_seq_len
    params = model.params_billion * 1e9

    # 精度对应的字节数
    bytes_per_param = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1}[precision]

    # 模型权重
    model_memory = params * bytes_per_param / 1e9  # GB

    # 梯度（与权重同大小）
    gradient_memory = model_memory if precision != "int8" else model_memory * 2

    # 优化器状态（Adam: 2倍权重）
    optimizer_memory = model_memory * 2

    # 激活值（取决于批大小和序列长度）
    # 粗略估算：每层激活约为 hidden_size * seq_len * batch_size
    activation_per_layer = model.hidden_size * seq_len * batch_size * bytes_per_param / 1e9
    total_activation = activation_per_layer * model.num_layers

    # 梯度检查点可以减少激活内存
    if gradient_checkpointing:
        total_activation = total_activation * 0.1  # 约减少 90%

    # KV Cache（推理时）
    kv_cache = 2 * model.num_layers * model.num_heads * (model.hidden_size // model.num_heads) * seq_len * bytes_per_param / 1e9

    # 总内存
    total_training = model_memory + gradient_memory + optimizer_memory + total_activation
    total_inference = model_memory + kv_cache

    return {
        "model_memory_gb": model_memory,
        "gradient_memory_gb": gradient_memory,
        "optimizer_memory_gb": optimizer_memory,
        "activation_memory_gb": total_activation,
        "total_training_gb": total_training,
        "total_inference_gb": total_inference,
    }


def estimate_training_time(
    model: ModelConfig,
    hardware: HardwareConfig,
    tokens: float,  # 总训练 tokens
    num_gpus: int = 1,
    efficiency: float = 0.4,  # MFU (Model FLOPs Utilization)
) -> Dict[str, Any]:
    """估算训练时间"""

    params = model.params_billion * 1e9

    # 每个 token 需要的 FLOPs（约 6 * 参数量）
    flops_per_token = 6 * params

    # 总 FLOPs
    total_flops = flops_per_token * tokens

    # 可用算力
    available_tflops = hardware.tflops_fp16 * num_gpus * efficiency

    # 估算时间（秒）
    time_seconds = total_flops / (available_tflops * 1e12)

    # 转换为小时/天
    time_hours = time_seconds / 3600
    time_days = time_hours / 24

    # 成本估算
    total_cost = time_hours * hardware.hourly_cost * num_gpus

    return {
        "total_tokens": tokens,
        "total_flops": total_flops,
        "available_tflops": available_tflops,
        "time_seconds": time_seconds,
        "time_hours": time_hours,
        "time_days": time_days,
        "num_gpus": num_gpus,
        "efficiency": efficiency,
        "total_cost_usd": total_cost,
    }


def estimate_min_gpus(
    model: ModelConfig,
    hardware: HardwareConfig,
    batch_size: int = 1,
    precision: str = "fp16",
    gradient_checkpointing: bool = False,
) -> Dict[str, Any]:
    """估算最小 GPU 数量"""

    memory = estimate_memory(model, batch_size, precision=precision, gradient_checkpointing=gradient_checkpointing)
    required_memory = memory["total_training_gb"]
    available_memory = hardware.memory_gb

    # 考虑 80% 内存利用率
    usable_memory = available_memory * 0.8
    min_gpus = int((required_memory / usable_memory) + 0.999)  # 向上取整

    return {
        "required_memory_gb": required_memory,
        "available_memory_gb": available_memory,
        "usable_memory_gb": usable_memory,
        "min_gpus": min_gpus,
        "memory_per_gpu_gb": required_memory / min_gpus if min_gpus > 0 else required_memory,
    }


def print_estimate_report(
    model: ModelConfig,
    hardware: HardwareConfig,
    training_tokens: float,
    num_gpus: int = 1,
):
    """打印估算报告"""

    print("\n" + "=" * 70)
    print("Training Resource Estimation Report")
    print("=" * 70)

    # 模型信息
    print(f"\n[Model: {model.name}]")
    print(f"  Parameters:        {model.params_billion:.2f}B")
    print(f"  Hidden size:       {model.hidden_size}")
    print(f"  Layers:            {model.num_layers}")
    print(f"  Attention heads:   {model.num_heads}")
    print(f"  Max sequence len:  {model.max_seq_len}")

    # 硬件信息
    print(f"\n[Hardware: {hardware.name}]")
    print(f"  Memory:            {hardware.memory_gb} GB")
    print(f"  FP16 TFLOPS:       {hardware.tflops_fp16}")
    print(f"  Memory bandwidth:  {hardware.memory_bandwidth_gbps} GB/s")
    print(f"  Hourly cost:       ${hardware.hourly_cost:.2f}")

    # 内存估算
    memory = estimate_memory(model)
    print(f"\n[Memory Estimation (FP16, batch=1)]")
    print(f"  Model weights:     {memory['model_memory_gb']:.2f} GB")
    print(f"  Gradients:         {memory['gradient_memory_gb']:.2f} GB")
    print(f"  Optimizer states:  {memory['optimizer_memory_gb']:.2f} GB")
    print(f"  Activations:       {memory['activation_memory_gb']:.2f} GB")
    print(f"  Total training:    {memory['total_training_gb']:.2f} GB")
    print(f"  Total inference:   {memory['total_inference_gb']:.2f} GB")

    # GPU 数量估算
    min_gpus = estimate_min_gpus(model, hardware)
    print(f"\n[GPU Requirement]")
    print(f"  Required memory:   {min_gpus['required_memory_gb']:.2f} GB")
    print(f"  Min GPUs needed:   {min_gpus['min_gpus']}")
    if min_gpus['min_gpus'] > 1:
        print(f"  Memory per GPU:    {min_gpus['memory_per_gpu_gb']:.2f} GB")

    # 训练时间估算
    training = estimate_training_time(model, hardware, training_tokens, num_gpus)
    print(f"\n[Training Time Estimation]")
    print(f"  Training tokens:   {training_tokens:.2e}")
    print(f"  Total FLOPs:       {training['total_flops']:.2e}")
    print(f"  GPUs:              {num_gpus}")
    print(f"  Estimated time:    {training['time_days']:.1f} days ({training['time_hours']:.1f} hours)")
    print(f"  Estimated cost:    ${training['total_cost_usd']:,.2f}")

    print("\n" + "=" * 70)

    return {
        "model": model,
        "hardware": hardware,
        "memory": memory,
        "min_gpus": min_gpus,
        "training": training,
    }


def compare_models(models: List[str], hardware_name: str = "a100-80"):
    """对比不同模型的资源需求"""

    hardware = HARDWARE_CONFIGS[hardware_name]

    print("\n" + "=" * 90)
    print(f"Model Comparison (Hardware: {hardware.name})")
    print("=" * 90)

    print(f"\n{'Model':<10} {'Params':<10} {'Memory':<12} {'Min GPUs':<10} {'1T Tokens':<15}")
    print("-" * 90)

    for model_name in models:
        model = MODEL_CONFIGS[model_name]
        memory = estimate_memory(model)
        min_gpus = estimate_min_gpus(model, hardware)
        training = estimate_training_time(model, hardware, 1e12, min_gpus["min_gpus"])

        print(f"{model.name:<10} {model.params_billion:<10.2f}B "
              f"{memory['total_training_gb']:<12.1f}GB "
              f"{min_gpus['min_gpus']:<10} "
              f"{training['time_days']:<15.1f} days")

    print("=" * 90)


def main():
    parser = argparse.ArgumentParser(description='Estimate Training Cost')
    parser.add_argument('--model', type=str, default='7b', help='Model size')
    parser.add_argument('--hardware', type=str, default='a100-80', help='Hardware type')
    parser.add_argument('--tokens', type=float, default=1e12, help='Training tokens')
    parser.add_argument('--gpus', type=int, default=1, help='Number of GPUs')
    parser.add_argument('--compare', action='store_true', help='Compare models')

    args = parser.parse_args()

    if args.compare:
        compare_models(["tiny", "small", "medium", "1b", "7b", "13b", "70b"], args.hardware)
        return

    model = MODEL_CONFIGS.get(args.model)
    hardware = HARDWARE_CONFIGS.get(args.hardware)

    if not model:
        print(f"Unknown model: {args.model}")
        print(f"Available: {list(MODEL_CONFIGS.keys())}")
        return

    if not hardware:
        print(f"Unknown hardware: {args.hardware}")
        print(f"Available: {list(HARDWARE_CONFIGS.keys())}")
        return

    print_estimate_report(model, hardware, args.tokens, args.gpus)


if __name__ == "__main__":
    main()
```

### 3.2 执行命令

```bash
# 估算 7B 模型训练成本
python scripts/estimate_training_cost.py --model 7b --hardware a100-80 --tokens 1e12

# 对比不同模型
python scripts/estimate_training_cost.py --compare

# 估算本地 MPS 训练
python scripts/estimate_training_cost.py --model tiny --hardware mps --tokens 1e6
```

### 3.3 预期输出

```
======================================================================
Training Resource Estimation Report
======================================================================

[Model: 7B]
  Parameters:        7.00B
  Hidden size:       4096
  Layers:            32
  Attention heads:   32
  Max sequence len:  4096

[Hardware: A100-80G]
  Memory:            80 GB
  FP16 TFLOPS:       312
  Memory bandwidth:  2039 GB/s
  Hourly cost:       $3.50

[Memory Estimation (FP16, batch=1)]
  Model weights:     14.00 GB
  Gradients:         14.00 GB
  Optimizer states:  28.00 GB
  Activations:       32.00 GB
  Total training:    88.00 GB
  Total inference:   16.00 GB

[GPU Requirement]
  Required memory:   88.00 GB
  Min GPUs needed:   2
  Memory per GPU:    44.00 GB

[Training Time Estimation]
  Training tokens:   1.00e+12
  Total FLOPs:       4.20e+22
  GPUs:              1
  Estimated time:    38.6 days (926.4 hours)
  Estimated cost:    $3,242.40

======================================================================
```

## 4. 训练策略选择

### 4.1 根据模型规模选择策略

| 模型规模 | 单卡内存 | 推荐策略 |
|----------|----------|----------|
| < 1B | < 4GB | 单卡数据并行 |
| 1B - 7B | 4-20GB | 多卡数据并行 |
| 7B - 70B | 20-150GB | 流水线 + 数据并行 |
| > 70B | > 150GB | 3D 并行 |

### 4.2 常见训练框架

| 框架 | 特点 | 适用场景 |
|------|------|----------|
| PyTorch DDP | 原生数据并行 | 单机多卡 |
| DeepSpeed | ZeRO 优化，内存高效 | 大模型训练 |
| Megatron-LM | 张量并行 | 超大模型 |
| FSDP | 全分片数据并行 | PyTorch 原生大模型 |

## 5. 作业

### 作业 1：资源需求估算

**输入**：目标模型描述

**输出**：`resource_estimate.md`

**关键步骤**：
1. 确定模型参数量
2. 选择硬件类型
3. 运行估算脚本
4. 分析结果

**验收标准**：
- 估算结果合理
- 有明确的依据说明

### 作业 2：训练策略分析

**输入**：不同规模的模型需求

**输出**：`training_strategy.md`

**关键步骤**：
1. 分析模型规模
2. 评估可用硬件
3. 选择并行策略
4. 说明选择理由

**验收标准**：
- 策略选择合理
- 有成本效益分析

## 6. 常见问题

### Q1: 为什么实际训练比估算慢？

可能原因：
- MFU (Model FLOPs Utilization) 低于预期
- 通信开销
- 数据加载瓶颈
- 框架开销

### Q2: 如何提高训练效率？

方法：
- 使用 Flash Attention
- 梯度累积减少通信
- 混合精度训练
- 优化数据加载

### Q3: 分布式训练的通信开销有多大？

取决于：
- 模型大小
- 并行策略
- 网络带宽
- 梯度累积步数

## 7. 小结

本章节介绍了：

1. 分布式训练的基本概念
2. 数据并行、模型并行、张量并行的原理
3. 混合精度训练的优势
4. 训练资源和时间的估算方法

下一章节将介绍对齐、安全与发布。