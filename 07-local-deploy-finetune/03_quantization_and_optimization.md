# 量化与推理优化

## 1. 学习目标

- 理解量化的基本原理和作用
- 掌握 FP16、INT8、INT4 等量化级别的特点
- 能够评估量化对模型质量的影响
- 能够根据场景选择合适的量化方案

## 2. 核心概念

### 2.1 为什么需要量化？

大语言模型的挑战：
- **内存占用大**：7B 参数模型 FP16 需要 ~14GB 内存
- **推理速度慢**：大量浮点运算
- **部署成本高**：需要高端硬件

量化的优势：
- **减少内存**：INT4 可将内存需求降低 75%
- **提升速度**：整数运算更快
- **降低门槛**：普通硬件也能运行

### 2.2 量化原理

量化是将高精度浮点数映射到低精度整数的过程：

```
FP32: 32 bits, 约 7 位有效数字
FP16: 16 bits, 约 3 位有效数字
INT8: 8 bits, 256 个离散值
INT4: 4 bits, 16 个离散值
```

量化公式：
```
量化: Q = round(R / S) + Z
反量化: R = (Q - Z) * S

其中:
- R: 原始浮点值
- Q: 量化整数值
- S: 缩放因子
- Z: 零点偏移
```

### 2.3 量化方法对比

| 方法 | 精度损失 | 压缩比 | 速度提升 | 复杂度 |
|------|----------|--------|----------|--------|
| FP16 | 极小 | 2x | 1.5-2x | 低 |
| INT8 (动态) | 小 | 4x | 2-3x | 中 |
| INT8 (静态) | 中 | 4x | 2-3x | 高 |
| INT4 (GPTQ) | 中等 | 8x | 3-4x | 高 |
| INT4 (GGUF Q4_K_M) | 中等 | 8x | 3-4x | 中 |

### 2.4 GGUF 量化格式

llama.cpp 提供的 GGUF 量化格式：

| 格式 | 说明 | 推荐场景 |
|------|------|----------|
| Q4_0 | 最基础 4-bit 量化 | 快速测试 |
| Q4_K_M | 改进 4-bit 量化 | 推荐使用 |
| Q5_K_M | 5-bit 量化 | 平衡质量和大小 |
| Q6_K | 6-bit 量化 | 更高质量 |
| Q8_0 | 8-bit 量化 | 最高质量 |

## 3. 量化实践

### 3.1 模型量化转换

创建 `scripts/quantize_model.py`：

```python
#!/usr/bin/env python3
"""
模型量化脚本
使用 llama.cpp 进行模型量化
"""

import subprocess
import os
import sys
from pathlib import Path


def check_llama_cpp():
    """检查 llama.cpp 是否安装"""
    try:
        result = subprocess.run(
            ["llama-quantize", "--help"],
            capture_output=True, text=True
        )
        return True
    except FileNotFoundError:
        print("[ERROR] llama.cpp 未安装")
        print("请安装: brew install llama.cpp")
        return False


def quantize_model(input_path: str, output_path: str, quant_type: str = "Q4_K_M"):
    """
    量化模型

    Args:
        input_path: 输入 GGUF 模型路径
        output_path: 输出量化模型路径
        quant_type: 量化类型 (Q4_K_M, Q5_K_M, Q8_0 等)
    """
    print(f"[量化] {input_path} -> {output_path}")
    print(f"  量化类型: {quant_type}")

    cmd = ["llama-quantize", input_path, output_path, quant_type]

    start_time = subprocess.time.time() if hasattr(subprocess, 'time') else 0
    result = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = subprocess.time.time() - start_time if hasattr(subprocess, 'time') else 0

    if result.returncode == 0:
        print(f"  量化成功")
        print(f"  输出文件: {output_path}")

        # 显示文件大小
        input_size = os.path.getsize(input_path) / (1024 ** 3)
        output_size = os.path.getsize(output_path) / (1024 ** 3)
        compression = (1 - output_size / input_size) * 100 if input_size > 0 else 0

        print(f"  原始大小: {input_size:.2f} GB")
        print(f"  量化大小: {output_size:.2f} GB")
        print(f"  压缩比例: {compression:.1f}%")

        return True
    else:
        print(f"  量化失败: {result.stderr}")
        return False


def list_quantization_types():
    """列出可用的量化类型"""
    print("\n可用的量化类型:")
    print("-" * 40)

    types = [
        ("Q4_0", "最基础 4-bit，最小体积"),
        ("Q4_1", "基础 4-bit，带偏移"),
        ("Q4_K_M", "改进 4-bit，推荐使用"),
        ("Q4_K_S", "小型 4-bit"),
        ("Q5_0", "基础 5-bit"),
        ("Q5_K_M", "改进 5-bit，平衡选择"),
        ("Q5_K_S", "小型 5-bit"),
        ("Q6_K", "6-bit，更高质量"),
        ("Q8_0", "8-bit，最高质量"),
    ]

    for name, desc in types:
        print(f"  {name:10s} - {desc}")


def main():
    print("=" * 60)
    print("模型量化工具")
    print("=" * 60)

    if not check_llama_cpp():
        return

    list_quantization_types()

    print("\n使用示例:")
    print("-" * 40)
    print("llama-quantize model-f16.gguf model-q4km.gguf Q4_K_M")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
```

### 3.2 量化性能基准测试

创建 `scripts/quant_benchmark.py`：

```python
#!/usr/bin/env python3
"""
量化性能基准测试
比较不同量化级别的性能和质量
"""

import subprocess
import time
import json
import os
from pathlib import Path
from typing import Dict, List, Optional
import requests


class QuantizationBenchmark:
    """量化基准测试类"""

    def __init__(self, model_dir: str = "models"):
        self.model_dir = Path(model_dir)
        self.results = []

    def check_ollama(self) -> bool:
        """检查 Ollama 服务状态"""
        try:
            response = requests.get("http://localhost:11434/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False

    def benchmark_ollama(self, model: str, prompt: str, n_runs: int = 3) -> Dict:
        """
        使用 Ollama 进行基准测试

        Args:
            model: 模型名称
            prompt: 测试提示词
            n_runs: 运行次数

        Returns:
            测试结果字典
        """
        print(f"\n[测试] {model}")

        if not self.check_ollama():
            print("  [ERROR] Ollama 服务未启动")
            return {"error": "Ollama service not available"}

        times = []
        tokens = []
        speeds = []

        for i in range(n_runs):
            try:
                start = time.time()
                response = requests.post(
                    "http://localhost:11434/api/generate",
                    json={
                        "model": model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "num_predict": 100,
                            "temperature": 0.7
                        }
                    },
                    timeout=120
                )
                elapsed = time.time() - start

                if response.status_code == 200:
                    result = response.json()
                    eval_count = result.get("eval_count", 0)
                    speed = eval_count / elapsed if elapsed > 0 else 0

                    times.append(elapsed)
                    tokens.append(eval_count)
                    speeds.append(speed)

                    print(f"  运行 {i+1}: {elapsed:.2f}s, {eval_count} tokens, {speed:.1f} tok/s")
                else:
                    print(f"  运行 {i+1}: 失败 - {response.status_code}")

            except Exception as e:
                print(f"  运行 {i+1}: 错误 - {e}")

        if not times:
            return {"error": "No successful runs"}

        return {
            "model": model,
            "n_runs": len(times),
            "avg_time": sum(times) / len(times),
            "avg_tokens": sum(tokens) / len(tokens),
            "avg_speed": sum(speeds) / len(speeds),
            "min_speed": min(speeds),
            "max_speed": max(speeds)
        }

    def benchmark_llamacpp(self, model_path: str, prompt: str, n_runs: int = 3) -> Dict:
        """
        使用 llama.cpp 进行基准测试

        Args:
            model_path: GGUF 模型路径
            prompt: 测试提示词
            n_runs: 运行次数

        Returns:
            测试结果字典
        """
        print(f"\n[测试] {model_path}")

        times = []

        for i in range(n_runs):
            try:
                start = time.time()
                result = subprocess.run(
                    [
                        "llama-cli",
                        "-m", model_path,
                        "-p", prompt,
                        "-n", "100",
                        "--metal",
                        "-ngl", "1",
                        "--no-display-prompt"
                    ],
                    capture_output=True,
                    text=True,
                    timeout=120
                )
                elapsed = time.time() - start
                times.append(elapsed)

                print(f"  运行 {i+1}: {elapsed:.2f}s")

            except Exception as e:
                print(f"  运行 {i+1}: 错误 - {e}")

        if not times:
            return {"error": "No successful runs"}

        return {
            "model": os.path.basename(model_path),
            "n_runs": len(times),
            "avg_time": sum(times) / len(times)
        }

    def quality_test(self, model: str, test_cases: List[Dict]) -> Dict:
        """
        质量测试

        Args:
            model: 模型名称
            test_cases: 测试用例列表

        Returns:
            质量评估结果
        """
        print(f"\n[质量测试] {model}")

        results = []

        for case in test_cases:
            prompt = case["prompt"]
            expected_keywords = case.get("keywords", [])

            try:
                response = requests.post(
                    "http://localhost:11434/api/generate",
                    json={
                        "model": model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"num_predict": 200}
                    },
                    timeout=60
                )

                if response.status_code == 200:
                    result = response.json()
                    output = result.get("response", "").lower()

                    # 检查关键词覆盖
                    found_keywords = [kw for kw in expected_keywords if kw.lower() in output]
                    coverage = len(found_keywords) / len(expected_keywords) if expected_keywords else 1.0

                    results.append({
                        "prompt": prompt[:50] + "...",
                        "coverage": coverage,
                        "output_len": len(output)
                    })

                    print(f"  测试: {prompt[:30]}...")
                    print(f"    关键词覆盖: {coverage:.1%}")

            except Exception as e:
                print(f"  测试失败: {e}")

        avg_coverage = sum(r["coverage"] for r in results) / len(results) if results else 0

        return {
            "model": model,
            "test_cases": len(results),
            "avg_keyword_coverage": avg_coverage
        }

    def run_full_benchmark(self) -> Dict:
        """运行完整基准测试"""
        print("=" * 60)
        print("量化性能基准测试")
        print("=" * 60)

        # 测试提示词
        prompt = "请解释什么是机器学习，并列举三个实际应用场景。"

        # 测试不同量化级别的模型
        models = [
            "qwen2.5:0.5b",      # 最小模型
            "qwen2.5:1.5b",      # 小模型
            "qwen2.5:1.5b-q4",   # 4-bit 量化
        ]

        # 性能测试
        print("\n" + "-" * 40)
        print("性能测试")
        print("-" * 40)

        performance_results = []
        for model in models:
            result = self.benchmark_ollama(model, prompt, n_runs=3)
            if "error" not in result:
                performance_results.append(result)

        # 质量测试
        print("\n" + "-" * 40)
        print("质量测试")
        print("-" * 40)

        test_cases = [
            {
                "prompt": "什么是深度学习？",
                "keywords": ["神经网络", "学习", "特征"]
            },
            {
                "prompt": "解释自然语言处理的概念。",
                "keywords": ["语言", "文本", "理解"]
            },
            {
                "prompt": "Python 有什么优势？",
                "keywords": ["简单", "库", "开发"]
            }
        ]

        quality_results = []
        for model in ["qwen2.5:1.5b", "qwen2.5:1.5b-q4"]:
            result = self.quality_test(model, test_cases)
            if "error" not in result:
                quality_results.append(result)

        # 汇总结果
        print("\n" + "=" * 60)
        print("测试报告")
        print("=" * 60)

        print("\n[性能对比]")
        print(f"{'模型':<20} {'平均速度 (tok/s)':<20} {'平均时间 (s)':<15}")
        print("-" * 55)
        for r in performance_results:
            print(f"{r['model']:<20} {r['avg_speed']:<20.1f} {r['avg_time']:<15.2f}")

        print("\n[质量对比]")
        print(f"{'模型':<20} {'关键词覆盖率':<15}")
        print("-" * 35)
        for r in quality_results:
            print(f"{r['model']:<20} {r['avg_keyword_coverage']:<15.1%}")

        return {
            "performance": performance_results,
            "quality": quality_results
        }


def main():
    benchmark = QuantizationBenchmark()

    # 检查 Ollama
    if not benchmark.check_ollama():
        print("[ERROR] 请先启动 Ollama 服务: ollama serve")
        return

    # 运行基准测试
    results = benchmark.run_full_benchmark()

    # 保存结果
    output_path = "benchmark_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存到: {output_path}")


if __name__ == "__main__":
    main()
```

执行基准测试：

```bash
# 安装依赖
pip install requests

# 运行基准测试
python scripts/quant_benchmark.py
```

预期结果：

```
============================================================
量化性能基准测试
============================================================

----------------------------------------
性能测试
----------------------------------------

[测试] qwen2.5:0.5b
  运行 1: 0.89s, 85 tokens, 95.5 tok/s
  运行 2: 0.92s, 82 tokens, 89.1 tok/s
  运行 3: 0.88s, 87 tokens, 98.9 tok/s

[测试] qwen2.5:1.5b
  运行 1: 1.45s, 78 tokens, 53.8 tok/s
  运行 2: 1.52s, 75 tokens, 49.3 tok/s
  运行 3: 1.48s, 80 tokens, 54.1 tok/s

----------------------------------------
质量测试
----------------------------------------

[质量测试] qwen2.5:1.5b
  测试: 什么是深度学习？...
    关键词覆盖: 66.7%
  测试: 解释自然语言处理的概念。...
    关键词覆盖: 100.0%

============================================================
测试报告
============================================================

[性能对比]
模型                 平均速度 (tok/s)     平均时间 (s)
-------------------------------------------------------
qwen2.5:0.5b         94.5                0.90
qwen2.5:1.5b         52.4                1.48

[质量对比]
模型                 关键词覆盖率
-----------------------------------
qwen2.5:1.5b         83.3%
```

## 4. 量化方案选择指南

### 4.1 决策树

```
开始
  │
  ├─ 内存 < 8GB?
  │   └─ 是 → 使用 INT4 量化 + 小模型 (0.5B-1.5B)
  │
  ├─ 内存 8-16GB?
  │   ├─ 追求速度? → INT4 量化
  │   └─ 追求质量? → INT8 量化
  │
  ├─ 内存 > 16GB?
  │   ├─ 快速响应? → INT4/INT8
  │   └─ 高质量输出? → FP16
  │
  └─ 场景需求
      ├─ 代码生成 → 优先质量 (INT8/FP16)
      ├─ 日常对话 → 平衡选择 (INT4)
      └─ 批量处理 → 优先速度 (INT4)
```

### 4.2 量化选择表

| 场景 | 推荐量化 | 推荐模型规模 | 理由 |
|------|----------|--------------|------|
| 快速对话 | INT4 (Q4_K_M) | 1.5B-3B | 速度快，质量可接受 |
| 代码生成 | INT8 / FP16 | 7B+ | 需要较高精度 |
| 知识问答 | INT4 (Q5_K_M) | 3B-7B | 平衡质量和速度 |
| 创意写作 | INT8 / FP16 | 7B+ | 需要保持创意性 |
| 实时翻译 | INT4 | 1.5B-3B | 需要快速响应 |

## 5. 内存优化技巧

### 5.1 KV Cache 优化

```python
# KV Cache 大小估算
# 每个 token 需要的 KV cache 内存：
# = 2 (K + V) × layers × hidden_dim × precision_bytes

def estimate_kv_cache(layers, hidden_dim, seq_len, precision="fp16"):
    """
    估算 KV cache 内存需求

    Args:
        layers: 层数
        hidden_dim: 隐藏维度
        seq_len: 序列长度
        precision: 精度 (fp16, int8)
    """
    bytes_per_param = 2 if precision == "fp16" else 1
    bytes_per_token = 2 * layers * hidden_dim * bytes_per_param
    total_bytes = bytes_per_token * seq_len

    return total_bytes / (1024 ** 3)  # GB

# 示例：7B 模型
# layers=32, hidden_dim=4096, seq_len=4096
# FP16: ~4 GB KV cache
# INT8: ~2 GB KV cache
```

### 5.2 批处理优化

```python
# 批处理推理示例
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def batch_generate(model, tokenizer, prompts, batch_size=4):
    """批量生成以提高吞吐"""
    results = []

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i+batch_size]

        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False
            )

        for output in outputs:
            results.append(tokenizer.decode(output, skip_special_tokens=True))

    return results
```

## 6. 验收标准

| 验收项 | 标准 | 验证方法 |
|--------|------|----------|
| 量化理解 | 能解释量化原理和类型 | 口头问答或书面报告 |
| 方案选择 | 能根据场景选择合适量化 | 决策分析报告 |
| 性能测试 | 完成至少 2 种量化对比 | 基准测试脚本输出 |
| 质量评估 | 有量化前后质量对比 | 质量测试报告 |

## 7. 作业

### 作业 1：量化方案报告

**输入**：本地硬件配置和使用场景

**输出**：量化方案报告 `quantization_report.md`

**关键步骤**：
1. 分析本地硬件资源
2. 确定 2-3 个典型使用场景
3. 选择合适的量化方案
4. 说明选择理由

**验收标准**：
- 报告包含硬件分析
- 有明确的场景定义
- 量化选择有合理依据

### 作业 2：性能基准测试

**输入**：至少 2 个不同量化的模型

**输出**：基准测试报告 `benchmark_report.md`

**关键步骤**：
1. 运行基准测试脚本
2. 记录性能数据（延迟、吞吐）
3. 进行质量对比测试
4. 分析结果并给出结论

**验收标准**：
- 有明确的性能数据
- 有质量对比分析
- 给出推荐方案

**失败样例说明**：
- Ollama 服务未启动：先运行 `ollama serve`
- 模型未下载：先运行 `ollama pull <model>`
- 内存不足：使用更小的模型或量化级别

## 8. 常见问题

### Q1: INT4 量化会损失多少质量？

质量损失取决于模型和任务：
- 简单对话任务：约 2-5% 损失
- 代码生成任务：约 5-10% 损失
- 复杂推理任务：约 10-15% 损失

建议：对关键任务进行 A/B 测试验证。

### Q2: macOS MPS 支持哪些量化格式？

- 完全支持：FP16、FP32
- 部分支持：INT8（需特定实现）
- GGUF 优先：llama.cpp 的 GGUF 格式兼容性最好

### Q3: 如何判断量化是否适合我的场景？

```python
# 简单测试流程
# 1. 准备测试数据集
# 2. 分别用 FP16 和 INT4 生成结果
# 3. 计算相似度或人工评估
# 4. 如果差异 < 5%，量化可行
```

## 9. 小结

本章节介绍了：

1. 量化的基本原理和作用
2. 不同量化级别的特点和适用场景
3. 量化性能基准测试方法
4. 量化方案选择指南
5. 内存优化技巧

下一章节将介绍 LoRA/QLoRA 微调技术。