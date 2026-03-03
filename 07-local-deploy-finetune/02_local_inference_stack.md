# 本地推理栈搭建

## 1. 学习目标

- 在本地启动模型服务并调用
- 掌握 Ollama 和 llama.cpp 两种推理框架
- 理解 macOS MPS 后端的配置与使用

## 2. 核心概念

### 2.1 本地推理框架对比

| 框架 | 优势 | 劣势 | macOS 支持 |
|------|------|------|------------|
| Ollama | 开箱即用、模型管理方便 | 定制性较低 | 原生支持 |
| llama.cpp | 高效、可定制性强 | 配置复杂 | 原生支持 |
| vLLM | 高吞吐、生产级 | 主要面向 CUDA | 有限支持 |
| Text Generation WebUI | 可视化界面 | 资源占用较高 | 支持 |

### 2.2 GGUF 格式

GGUF (GPT-Generated Unified Format) 是 llama.cpp 推出的模型格式：

- 单文件包含所有模型信息
- 支持多种量化级别
- 内存映射加载，启动快速
- 跨平台兼容

### 2.3 MPS 后端

Metal Performance Shaders (MPS) 是 Apple 的 GPU 加速框架：

- 利用 Apple Silicon 的 GPU 算力
- 统一内存架构，减少数据拷贝
- PyTorch 2.0+ 原生支持

## 3. Ollama 安装与使用

### 3.1 安装 Ollama

```bash
# 方法 1: 官方安装脚本（推荐）
curl -fsSL https://ollama.com/install.sh | sh

# 方法 2: Homebrew
brew install ollama

# 验证安装
ollama --version
```

### 3.2 启动服务

```bash
# 启动 Ollama 服务（后台运行）
ollama serve &

# 检查服务状态
curl http://localhost:11434/api/tags

# 预期输出：返回空列表或已下载模型列表
# {"models": []}
```

### 3.3 下载和运行模型

```bash
# 下载模型（首次运行会自动下载）
ollama pull qwen2.5:1.5b

# 查看已下载模型
ollama list

# 运行模型（交互模式）
ollama run qwen2.5:1.5b

# 在交互模式中测试
>>> 你好，请介绍一下自己
>>> /bye  # 退出
```

### 3.4 通过 API 调用

```bash
# 生成接口
curl http://localhost:11434/api/generate -d '{
  "model": "qwen2.5:1.5b",
  "prompt": "为什么天空是蓝色的？",
  "stream": false
}'

# 聊天接口
curl http://localhost:11434/api/chat -d '{
  "model": "qwen2.5:1.5b",
  "messages": [
    {"role": "user", "content": "你好"}
  ],
  "stream": false
}'
```

### 3.5 Python SDK 调用

创建 `scripts/test_ollama.py`：

```python
#!/usr/bin/env python3
"""
Ollama Python SDK 测试脚本
"""

import requests
import json
import time

def test_ollama_api():
    """测试 Ollama API 连接"""
    base_url = "http://localhost:11434"

    # 测试服务状态
    try:
        response = requests.get(f"{base_url}/api/tags")
        print(f"[OK] Ollama 服务运行中")
        print(f"     已有模型: {response.json().get('models', [])}")
    except Exception as e:
        print(f"[ERROR] Ollama 服务未启动: {e}")
        return False

    return True


def generate_text(model: str, prompt: str, stream: bool = False):
    """生成文本"""
    base_url = "http://localhost:11434"

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": stream
    }

    start_time = time.time()
    response = requests.post(
        f"{base_url}/api/generate",
        json=payload
    )
    elapsed = time.time() - start_time

    result = response.json()
    generated_text = result.get("response", "")

    print(f"\n[生成结果]")
    print(f"  模型: {model}")
    print(f"  耗时: {elapsed:.2f}s")
    print(f"  输出: {generated_text[:200]}..." if len(generated_text) > 200 else f"  输出: {generated_text}")

    return generated_text


def chat(model: str, messages: list):
    """聊天接口"""
    base_url = "http://localhost:11434"

    payload = {
        "model": model,
        "messages": messages,
        "stream": False
    }

    start_time = time.time()
    response = requests.post(
        f"{base_url}/api/chat",
        json=payload
    )
    elapsed = time.time() - start_time

    result = response.json()
    assistant_message = result.get("message", {}).get("content", "")

    print(f"\n[聊天结果]")
    print(f"  模型: {model}")
    print(f"  耗时: {elapsed:.2f}s")
    print(f"  回复: {assistant_message[:200]}..." if len(assistant_message) > 200 else f"  回复: {assistant_message}")

    return assistant_message


def benchmark(model: str, prompts: list):
    """性能基准测试"""
    print(f"\n[基准测试] 模型: {model}")

    total_time = 0
    total_tokens = 0

    for i, prompt in enumerate(prompts):
        start_time = time.time()
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": model, "prompt": prompt, "stream": False}
        )
        elapsed = time.time() - start_time

        result = response.json()
        generated = result.get("response", "")
        tokens = result.get("eval_count", 0)

        total_time += elapsed
        total_tokens += tokens

        print(f"  测试 {i+1}: {elapsed:.2f}s, {tokens} tokens, {tokens/elapsed:.1f} tok/s")

    print(f"\n  平均: {total_time/len(prompts):.2f}s, {total_tokens/total_time:.1f} tok/s")


def main():
    print("=" * 60)
    print("Ollama 推理测试")
    print("=" * 60)

    # 测试服务
    if not test_ollama_api():
        return

    model = "qwen2.5:1.5b"

    # 测试生成
    print("\n" + "-" * 60)
    print("测试 1: 文本生成")
    print("-" * 60)
    generate_text(model, "请用一句话解释什么是机器学习。")

    # 测试聊天
    print("\n" + "-" * 60)
    print("测试 2: 多轮对话")
    print("-" * 60)
    chat(model, [
        {"role": "system", "content": "你是一个友好的助手。"},
        {"role": "user", "content": "你好，请介绍一下自己。"}
    ])

    # 性能测试
    print("\n" + "-" * 60)
    print("测试 3: 性能基准")
    print("-" * 60)
    benchmark(model, [
        "什么是人工智能？",
        "解释一下深度学习的概念。",
        "自然语言处理有哪些应用？"
    ])

    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
```

执行测试：

```bash
# 安装依赖
pip install requests

# 运行测试
python scripts/test_ollama.py
```

预期结果：

```
============================================================
Ollama 推理测试
============================================================
[OK] Ollama 服务运行中
     已有模型: [...]

------------------------------------------------------------
测试 1: 文本生成
------------------------------------------------------------

[生成结果]
  模型: qwen2.5:1.5b
  耗时: 1.23s
  输出: 机器学习是人工智能的一个分支，它使计算机能够从数据中学习并改进...

------------------------------------------------------------
测试 2: 多轮对话
------------------------------------------------------------

[聊天结果]
  模型: qwen2.5:1.5b
  耗时: 0.89s
  回复: 你好！我是一个人工智能助手，很高兴认识你...

------------------------------------------------------------
测试 3: 性能基准
------------------------------------------------------------

[基准测试] 模型: qwen2.5:1.5b
  测试 1: 1.12s, 45 tokens, 40.2 tok/s
  测试 2: 1.34s, 52 tokens, 38.8 tok/s
  测试 3: 1.28s, 48 tokens, 37.5 tok/s

  平均: 1.25s, 38.8 tok/s

============================================================
测试完成
============================================================
```

## 4. llama.cpp 安装与使用

### 4.1 安装 llama.cpp

```bash
# 方法 1: Homebrew（推荐）
brew install llama.cpp

# 验证安装
llama-cli --version

# 方法 2: 从源码编译（支持 MPS 加速）
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
cmake -B build -DLLAMA_METAL=ON
cmake --build build --config Release
```

### 4.2 下载 GGUF 模型

```bash
# 创建模型目录
mkdir -p models

# 下载示例模型（从 HuggingFace）
# 使用 huggingface-cli 下载
pip install huggingface_hub

# 下载 Qwen2.5-1.5B-Instruct GGUF
huggingface-cli download \
    Qwen/Qwen2.5-1.5B-Instruct-GGUF \
    qwen2.5-1.5b-instruct-q4_k_m.gguf \
    --local-dir models

# 或使用 wget 直接下载
wget -O models/qwen2.5-1.5b-q4km.gguf \
    "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
```

### 4.3 命令行推理

```bash
# 基本推理
llama-cli -m models/qwen2.5-1.5b-q4km.gguf \
    -p "你好，请介绍一下自己" \
    -n 128

# 交互模式
llama-cli -m models/qwen2.5-1.5b-q4km.gguf \
    -cnv \
    --chat-template qwen

# 使用 MPS 加速（Metal）
llama-cli -m models/qwen2.5-1.5b-q4km.gguf \
    -p "你好" \
    -n 128 \
    -ngl 1 \
    --metal

# 参数说明:
# -m: 模型路径
# -p: 提示词
# -n: 最大生成 token 数
# -cnv: 对话模式
# -ngl: GPU 层数（1 表示全部使用 GPU）
# --metal: 启用 Metal 加速
```

### 4.4 启动服务模式

```bash
# 启动 HTTP 服务
llama-server -m models/qwen2.5-1.5b-q4km.gguf \
    --host 0.0.0.0 \
    --port 8080 \
    -ngl 1 \
    --metal

# 在另一个终端测试
curl http://localhost:8080/completion \
    -H "Content-Type: application/json" \
    -d '{
        "prompt": "什么是机器学习？",
        "n_predict": 128
    }'

# OpenAI 兼容接口
curl http://localhost:8080/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "local-model",
        "messages": [
            {"role": "user", "content": "你好"}
        ]
    }'
```

## 5. PyTorch MPS 直接推理

### 5.1 使用 Transformers + MPS

创建 `scripts/test_mps_inference.py`：

```python
#!/usr/bin/env python3
"""
PyTorch MPS 推理测试
使用 transformers 库直接在 MPS 上推理
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import time


def check_mps():
    """检查 MPS 可用性"""
    print("[MPS 检查]")
    print(f"  PyTorch 版本: {torch.__version__}")
    print(f"  MPS 可用: {torch.backends.mps.is_available()}")
    print(f"  MPS 已编译: {torch.backends.mps.is_built()}")

    if torch.backends.mps.is_available():
        print(f"  设备: MPS (Metal Performance Shaders)")
        return "mps"
    else:
        print(f"  设备: CPU (MPS 不可用)")
        return "cpu"


def load_model(model_name: str, device: str):
    """加载模型"""
    print(f"\n[加载模型] {model_name}")

    start_time = time.time()

    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device == "mps" else torch.float32,
        device_map=device,
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )

    elapsed = time.time() - start_time
    print(f"  加载耗时: {elapsed:.2f}s")

    return model, tokenizer


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 128):
    """生成文本"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    start_time = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    elapsed = time.time() - start_time

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # 计算生成速度
    input_tokens = inputs["input_ids"].shape[1]
    output_tokens = outputs.shape[1]
    new_tokens = output_tokens - input_tokens
    speed = new_tokens / elapsed if elapsed > 0 else 0

    print(f"\n[生成结果]")
    print(f"  输入 tokens: {input_tokens}")
    print(f"  输出 tokens: {new_tokens}")
    print(f"  耗时: {elapsed:.2f}s")
    print(f"  速度: {speed:.1f} tok/s")
    print(f"  输出: {generated_text[len(prompt):][:200]}...")

    return generated_text


def benchmark_mps_vs_cpu(model_name: str):
    """MPS vs CPU 性能对比"""
    print("\n" + "=" * 60)
    print(f"性能对比测试: {model_name}")
    print("=" * 60)

    prompt = "请简要解释什么是机器学习，以及它的主要应用领域。"

    for device in ["cpu", "mps"]:
        if device == "mps" and not torch.backends.mps.is_available():
            print(f"\n[跳过] MPS 不可用")
            continue

        print(f"\n{'='*20} {device.upper()} {'='*20}")

        model, tokenizer = load_model(model_name, device)

        # 预热
        _ = generate(model, tokenizer, "Hello", max_new_tokens=10)

        # 正式测试
        for i in range(3):
            print(f"\n--- 测试 {i+1}/3 ---")
            generate(model, tokenizer, prompt, max_new_tokens=64)

        # 清理内存
        del model
        torch.mps.empty_cache() if device == "mps" else None


def main():
    print("=" * 60)
    print("PyTorch MPS 推理测试")
    print("=" * 60)

    device = check_mps()

    # 使用小模型测试
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"

    print(f"\n[测试模型] {model_name}")

    model, tokenizer = load_model(model_name, device)

    prompts = [
        "什么是人工智能？",
        "请解释机器学习的基本概念。",
        "深度学习有哪些应用？"
    ]

    for prompt in prompts:
        print(f"\n{'='*20}")
        print(f"提示词: {prompt}")
        generate(model, tokenizer, prompt, max_new_tokens=64)

    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
```

执行测试：

```bash
# 安装依赖
pip install torch transformers

# 运行测试
python scripts/test_mps_inference.py
```

## 6. 框架对比测试

创建 `scripts/compare_frameworks.py`：

```python
#!/usr/bin/env python3
"""
推理框架对比测试
比较 Ollama 和 llama.cpp 的性能
"""

import requests
import time
import subprocess
import json


def test_ollama(model: str, prompt: str, n_runs: int = 3):
    """测试 Ollama 性能"""
    print(f"\n[Ollama 测试] 模型: {model}")

    times = []
    tokens = []

    for i in range(n_runs):
        start = time.time()
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": model, "prompt": prompt, "stream": False}
        )
        elapsed = time.time() - start

        result = response.json()
        eval_count = result.get("eval_count", 0)

        times.append(elapsed)
        tokens.append(eval_count)

        print(f"  运行 {i+1}: {elapsed:.2f}s, {eval_count} tokens")

    avg_time = sum(times) / len(times)
    avg_tokens = sum(tokens) / len(tokens)
    speed = avg_tokens / avg_time

    print(f"  平均: {avg_time:.2f}s, {speed:.1f} tok/s")

    return {"avg_time": avg_time, "avg_tokens": avg_tokens, "speed": speed}


def test_llamacpp(model_path: str, prompt: str, n_runs: int = 3):
    """测试 llama.cpp 性能"""
    print(f"\n[llama.cpp 测试] 模型: {model_path}")

    times = []
    tokens = []

    for i in range(n_runs):
        start = time.time()
        result = subprocess.run(
            ["llama-cli", "-m", model_path, "-p", prompt, "-n", "64", "--metal", "-ngl", "1"],
            capture_output=True, text=True
        )
        elapsed = time.time() - start

        # 解析输出获取 token 数
        output = result.stdout
        # 简单估算: 输出长度 / 4 (中文字符约 4 bytes)
        estimated_tokens = len(output.split()[-64:]) if output else 0

        times.append(elapsed)
        tokens.append(estimated_tokens)

        print(f"  运行 {i+1}: {elapsed:.2f}s")

    avg_time = sum(times) / len(times)
    avg_tokens = sum(tokens) / len(tokens)
    speed = avg_tokens / avg_time if avg_time > 0 else 0

    print(f"  平均: {avg_time:.2f}s")

    return {"avg_time": avg_time, "avg_tokens": avg_tokens, "speed": speed}


def main():
    print("=" * 60)
    print("推理框架对比测试")
    print("=" * 60)

    prompt = "请用一句话解释什么是机器学习。"

    # 测试 Ollama
    try:
        ollama_result = test_ollama("qwen2.5:1.5b", prompt)
    except Exception as e:
        print(f"  Ollama 测试失败: {e}")
        ollama_result = None

    # 测试 llama.cpp
    model_path = "models/qwen2.5-1.5b-q4km.gguf"
    try:
        llamacpp_result = test_llamacpp(model_path, prompt)
    except Exception as e:
        print(f"  llama.cpp 测试失败: {e}")
        llamacpp_result = None

    # 输出对比结果
    print("\n" + "=" * 60)
    print("对比结果")
    print("=" * 60)

    if ollama_result:
        print(f"Ollama: {ollama_result['speed']:.1f} tok/s")
    if llamacpp_result:
        print(f"llama.cpp: {llamacpp_result['speed']:.1f} tok/s")


if __name__ == "__main__":
    main()
```

## 7. 验收标准

| 验收项 | 标准 | 验证方法 |
|--------|------|----------|
| Ollama 服务 | 服务正常运行 | `curl localhost:11434` 返回 JSON |
| 模型下载 | 至少下载一个模型 | `ollama list` 显示模型 |
| API 调用 | 生成接口返回有效结果 | Python 脚本正常输出 |
| MPS 加速 | MPS 设备可用 | PyTorch 脚本显示 MPS 可用 |
| 连续调用 | 10 次调用无失败 | 基准测试脚本通过 |

## 8. 作业

### 作业 1：本地推理服务部署

**输入**：本地 macOS 环境

**输出**：推理服务部署报告 `inference_report.md`

**关键步骤**：
1. 安装并配置 Ollama
2. 下载至少 2 个不同规模的模型
3. 测试 API 调用
4. 记录性能数据

**验收标准**：
- 报告包含服务启动命令和输出
- 至少 2 个模型的性能对比
- API 调用成功截图或日志

### 作业 2：MPS 推理对比

**输入**：PyTorch 环境

**输出**：MPS vs CPU 性能对比报告 `mps_comparison.md`

**关键步骤**：
1. 运行 MPS 检查脚本
2. 分别测试 MPS 和 CPU 推理
3. 记录并对比性能数据
4. 分析差异原因

**验收标准**：
- 包含 MPS 可用性检查结果
- 有明确的性能数据对比
- 有性能差异的分析说明

## 9. 常见问题

### Q1: Ollama 服务无法启动？

```bash
# 检查端口占用
lsof -i :11434

# 手动启动
ollama serve

# 检查日志
ollama logs
```

### Q2: 模型下载速度慢？

```bash
# 使用国内镜像
export OLLAMA_MIRRORS="https://your-mirror.com"

# 或手动下载 GGUF 文件后导入
ollama create mymodel -f Modelfile
```

### Q3: MPS 内存不足？

```bash
# 减少模型大小
ollama run qwen2.5:0.5b

# 或使用量化模型
ollama run qwen2.5:1.5b-q4
```

### Q4: llama.cpp 找不到模型？

```bash
# 使用绝对路径
llama-cli -m /absolute/path/to/model.gguf

# 或进入模型目录
cd models && llama-cli -m model.gguf
```

## 10. 小结

本章节介绍了：

1. Ollama 和 llama.cpp 两种主流推理框架
2. GGUF 模型格式的优势
3. MPS 后端的配置和使用
4. Python API 调用方法
5. 性能基准测试方法

下一章节将介绍量化技术和推理优化。