# 家用硬件与模型选型

## 1. 学习目标

- 理解本地部署的硬件约束与资源预算方法
- 能够根据硬件配置选择合适的模型规模
- 掌握 macOS arm64 + MPS 环境的特殊考量

## 2. 核心概念

### 2.1 模型参数量与显存/内存需求

模型推理和训练需要的内存主要由以下部分组成：

| 模型规模 | FP16 内存需求 | INT8 内存需求 | INT4 内存需求 |
|----------|---------------|---------------|---------------|
| 1B 参数 | ~2 GB | ~1 GB | ~0.5 GB |
| 3B 参数 | ~6 GB | ~3 GB | ~1.5 GB |
| 7B 参数 | ~14 GB | ~7 GB | ~3.5 GB |
| 13B 参数 | ~26 GB | ~13 GB | ~6.5 GB |
| 70B 参数 | ~140 GB | ~70 GB | ~35 GB |

**计算公式**：
- FP16: 参数量 × 2 bytes
- INT8: 参数量 × 1 byte
- INT4: 参数量 × 0.5 bytes

### 2.2 macOS Apple Silicon 特殊架构

Apple Silicon (M1/M2/M3/M4) 采用统一内存架构 (Unified Memory)：

- **优势**：CPU 和 GPU 共享内存，无需数据拷贝
- **约束**：内存总量固定，模型 + 系统 + 其他应用共享
- **MPS**：Metal Performance Shaders 提供加速计算

### 2.3 推理 vs 训练资源需求

| 场景 | 额外内存需求 | 说明 |
|------|--------------|------|
| 仅推理 | 模型权重 + KV Cache | 最小需求 |
| LoRA 微调 | 模型权重 + 梯度 + 优化器状态 | 约为推理的 1.5-2 倍 |
| 全量微调 | 模型权重 + 梯度 + 优化器状态 | 约为推理的 3-4 倍 |

## 3. 硬件检测脚本

创建 `check_hardware.py`：

```python
#!/usr/bin/env python3
"""
硬件资源检测脚本
适用于 macOS arm64 环境
"""

import subprocess
import platform
import sys

def check_macos_memory():
    """获取 macOS 内存信息"""
    try:
        result = subprocess.run(
            ['sysctl', '-n', 'hw.memsize'],
            capture_output=True, text=True
        )
        total_bytes = int(result.stdout.strip())
        total_gb = total_bytes / (1024 ** 3)

        # 获取可用内存
        result = subprocess.run(
            ['vm_stat'],
            capture_output=True, text=True
        )
        # 解析 vm_stat 输出
        lines = result.stdout.strip().split('\n')
        free_pages = 0
        for line in lines:
            if 'free' in line.lower():
                free_pages = int(line.split(':')[1].strip().rstrip('.'))
                break
        page_size = 4096  # macOS 默认页大小
        free_gb = (free_pages * page_size) / (1024 ** 3)

        return total_gb, free_gb
    except Exception as e:
        print(f"获取内存信息失败: {e}")
        return 0, 0

def check_disk_space():
    """获取磁盘空间"""
    try:
        result = subprocess.run(
            ['df', '-h', '/'],
            capture_output=True, text=True
        )
        lines = result.stdout.strip().split('\n')
        if len(lines) >= 2:
            parts = lines[1].split()
            total = parts[1]
            available = parts[3]
            return total, available
        return "Unknown", "Unknown"
    except Exception as e:
        print(f"获取磁盘信息失败: {e}")
        return "Unknown", "Unknown"

def check_mps_support():
    """检查 MPS (Metal Performance Shaders) 支持"""
    try:
        import torch
        mps_available = torch.backends.mps.is_available()
        mps_built = torch.backends.mps.is_built()
        return mps_available, mps_built
    except ImportError:
        return False, False

def check_apple_silicon():
    """检查是否为 Apple Silicon"""
    try:
        result = subprocess.run(
            ['sysctl', '-n', 'machdep.cpu.brand_string'],
            capture_output=True, text=True
        )
        cpu_info = result.stdout.strip()
        is_apple_silicon = 'Apple' in cpu_info
        return is_apple_silicon, cpu_info
    except Exception as e:
        return False, str(e)

def estimate_model_capacity(total_memory_gb):
    """估算可运行的模型规模"""
    # 预留 4GB 给系统和其他应用
    available = total_memory_gb - 4

    recommendations = []
    if available >= 32:
        recommendations.append(("70B INT4", "35GB", "可运行，速度较慢"))
    if available >= 16:
        recommendations.append(("13B INT4", "6.5GB", "推荐"))
        recommendations.append(("7B FP16", "14GB", "可运行"))
    if available >= 8:
        recommendations.append(("7B INT4", "3.5GB", "推荐"))
        recommendations.append(("3B FP16", "6GB", "可运行"))
    if available >= 4:
        recommendations.append(("3B INT4", "1.5GB", "推荐"))
        recommendations.append(("1B FP16", "2GB", "可运行"))

    return recommendations

def main():
    print("=" * 60)
    print("硬件资源检测报告")
    print("=" * 60)

    # 系统信息
    print(f"\n[系统信息]")
    print(f"  操作系统: {platform.system()} {platform.release()}")
    print(f"  架构: {platform.machine()}")

    # CPU 信息
    is_silicon, cpu_info = check_apple_silicon()
    print(f"\n[CPU 信息]")
    print(f"  处理器: {cpu_info}")
    print(f"  Apple Silicon: {'是' if is_silicon else '否'}")

    # 内存信息
    total_mem, free_mem = check_macos_memory()
    print(f"\n[内存信息]")
    print(f"  总内存: {total_mem:.1f} GB")
    print(f"  可用内存: {free_mem:.1f} GB")

    # 磁盘信息
    total_disk, avail_disk = check_disk_space()
    print(f"\n[磁盘信息]")
    print(f"  总空间: {total_disk}")
    print(f"  可用空间: {avail_disk}")

    # MPS 支持
    mps_avail, mps_built = check_mps_support()
    print(f"\n[MPS (Metal Performance Shaders)]")
    print(f"  已编译支持: {'是' if mps_built else '否'}")
    print(f"  可用: {'是' if mps_avail else '否'}")

    if mps_avail:
        print(f"  状态: MPS 加速已就绪")
    else:
        print(f"  状态: 将使用 CPU 推理（较慢）")

    # 模型推荐
    print(f"\n[模型推荐]")
    print(f"  可用推理内存: ~{total_mem - 4:.1f} GB (预留 4GB 给系统)")

    recommendations = estimate_model_capacity(total_mem)
    if recommendations:
        print(f"\n  推荐模型配置:")
        for model, size, note in recommendations[:5]:
            print(f"    - {model}: {size} ({note})")
    else:
        print(f"  警告: 内存可能不足以运行较大模型")

    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
```

### 3.1 执行命令

```bash
# 创建脚本
mkdir -p scripts
cat > scripts/check_hardware.py << 'EOF'
# 将上面的脚本内容粘贴到这里
EOF

# 运行检测
python scripts/check_hardware.py
```

### 3.2 预期结果

```
============================================================
硬件资源检测报告
============================================================

[系统信息]
  操作系统: Darwin 23.x.x
  架构: arm64

[CPU 信息]
  处理器: Apple M2 Pro
  Apple Silicon: 是

[内存信息]
  总内存: 16.0 GB
  可用内存: 8.5 GB

[磁盘信息]
  总空间: 512Gi
  可用空间: 256Gi

[MPS (Metal Performance Shaders)]
  已编译支持: 是
  可用: 是
  状态: MPS 加速已就绪

[模型推荐]
  可用推理内存: ~12.0 GB (预留 4GB 给系统)

  推荐模型配置:
    - 13B INT4: 6.5GB (推荐)
    - 7B FP16: 14GB (可运行)
    - 7B INT4: 3.5GB (推荐)
    - 3B FP16: 6GB (可运行)

============================================================
```

## 4. 模型选型决策表

### 4.1 基于内存的模型选型

| 可用内存 | 推荐模型 | 量化方式 | 适用场景 |
|----------|----------|----------|----------|
| 4-8 GB | Qwen2.5-1.5B, Phi-3-mini | INT4 | 轻量对话、快速响应 |
| 8-16 GB | Qwen2.5-3B, Llama-3.2-3B | INT4/FP16 | 通用对话、简单任务 |
| 16-32 GB | Qwen2.5-7B, Llama-3.1-8B | INT4/INT8 | 复杂推理、代码生成 |
| 32+ GB | Qwen2.5-14B, Llama-3.1-70B-INT4 | INT4 | 高质量生成、专业任务 |

### 4.2 macOS MPS 兼容性

| 模型格式 | MPS 支持 | 说明 |
|----------|----------|------|
| GGUF | 支持 (llama.cpp) | 推荐，最佳兼容性 |
| PyTorch (.bin) | 支持 | 需转换或直接加载 |
| Safetensors | 支持 | 推荐格式 |
| GPTQ/AWQ | 有限支持 | 部分量化格式不兼容 |

## 5. 作业

### 作业 1：硬件资源评估报告

**输入**：本地 macOS 环境

**输出**：硬件资源评估报告 `hardware_report.md`

**关键步骤**：
1. 运行 `check_hardware.py` 脚本
2. 记录 CPU、内存、磁盘、MPS 信息
3. 根据结果选择 3 个适合的模型
4. 说明每个模型的速度/效果预期

**验收标准**：
- 报告包含完整的硬件信息
- 模型选择与硬件配置匹配
- 有明确的选型理由

**失败样例说明**：
- MPS 不可用：检查 PyTorch 版本是否支持 MPS
- 内存检测失败：确认脚本有执行权限

### 作业 2：模型需求对比表

**输入**：目标模型列表（Qwen2.5-1.5B, Qwen2.5-7B, Llama-3.2-3B）

**输出**：模型需求对比表 `model_comparison.md`

**关键步骤**：
1. 查询各模型的参数量和许可证
2. 计算不同量化方式的内存需求
3. 评估在本机运行的可行性
4. 给出推荐配置

**验收标准**：
- 对比表包含至少 3 个模型
- 量化计算正确
- 有明确的推荐结论

## 6. 常见问题

### Q1: MPS 不可用怎么办？

检查 PyTorch 版本和安装方式：

```bash
# 检查 PyTorch 版本（需要 2.0+）
python -c "import torch; print(torch.__version__)"

# 重新安装支持 MPS 的 PyTorch
pip install --upgrade torch torchvision
```

### Q2: 内存不够怎么办？

1. 使用 INT4 量化模型
2. 选择更小的模型（如 1.5B 代替 7B）
3. 关闭其他应用程序
4. 使用 llama.cpp 的内存映射功能

### Q3: 如何确认模型可以运行？

```bash
# 使用 llama.cpp 测试
llama-cli -m model.gguf -p "Hello" -n 32

# 或使用 Ollama
ollama run qwen2.5:1.5b
```

## 7. 小结

本章节介绍了：

1. 模型参数量与内存需求的关系
2. macOS Apple Silicon 的特殊架构
3. 如何评估本地硬件资源
4. 如何选择合适的模型配置

下一章节将介绍如何在本地搭建推理栈。