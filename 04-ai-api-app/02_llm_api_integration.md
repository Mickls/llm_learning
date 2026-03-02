# LLM API 接入实战

## 1. 学习目标

完成本节后，你应该能独立完成这些事：

- 写出稳定的调用封装（含重试、超时、流式）
- 理解为什么要做超时与重试
- 实现指数退避与 jitter（随机扰动）
- 完成真实 API 验证并输出完整报告

## 2. 为什么需要可靠性封装

| 场景 | 无封装后果 | 有封装优势 |
|------|-----------|-----------|
| 网络抖动 | 请求直接失败 | 自动重试恢复 |
| API 限流 | 429 错误阻塞 | 退避重试绕过 |
| 服务超时 | 无限等待 | 快速失败降级 |
| 成本失控 | 无感知 | 监控告警 |

## 3. 学习前准备

### 3.1 环境变量配置

真实 API 调用需要配置：

```bash
# 阿里云百炼 API
export Ali_BAI_LIAN_API_KEY="your_api_key"
export LLM_BASE_URL="https://coding.dashscope.aliyuncs.com/v1"
```

### 3.2 可用模型名称

该端点支持的模型名称（已验证）：

| 模型 | 说明 | 推荐场景 |
|------|------|---------|
| `glm-5` | 智谱 GLM-5 | 通用对话 |
| `glm-4.7` | 智谱 GLM-4.7 | 通用对话 |
| `qwen3.5-plus` | 千问 Plus | 复杂任务 |
| `kimi-k2.5` | Kimi K2.5 | 长文本 |
| `MiniMax-M2.5` | MiniMax | 通用对话 |

**注意**: 常见的 `qwen-turbo`、`qwen-plus` 等名称在此端点不支持，请使用上表中的名称。

### 3.3 Mock 模式

如果只是学习流程，可先用 mock（本节脚本默认 mock），但最终必须完成真实 API 验证。

## 4. 依赖说明

本小节用标准库：

- `argparse`：命令行参数
- `time`：模拟流式输出和退避重试
- `random`：模拟临时失败场景和 jitter
- `json`：日志和报告输出

## 5. 核心概念详解

### 5.1 重试策略

| 策略 | 说明 | 适用场景 |
|------|------|---------|
| 固定间隔 | 每次等待相同时间 | 简单场景 |
| 指数退避 | 等待时间指数增长 | 限流场景 |
| 指数退避 + jitter | 加入随机扰动 | 生产环境 |

### 5.2 超时控制

| 超时类型 | 说明 | 推荐值 |
|---------|------|-------|
| 连接超时 | 建立 TCP 连接 | 5-10s |
| 读取超时 | 等待响应数据 | 30-60s |
| 总超时 | 完整请求周期 | 60-120s |

### 5.3 流式输出

| 模式 | 优势 | 劣势 |
|------|------|------|
| 同步 | 实现简单 | 用户等待长 |
| 流式 | 边收边渲染 | 实现复杂 |

## 6. 创建可运行脚本

创建 `api_client_demo.py`：

```python
import argparse
import json
import random
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class CallResult:
    """调用结果"""
    success: bool
    response: Optional[str]
    error_type: Optional[str]
    latency_ms: int
    retry_count: int


def call_once(prompt: str, timeout_ms: int = 5000) -> CallResult:
    """
    单次调用（mock 版本）
    实际使用时替换为真实 API 调用
    """
    start = time.time()

    # 模拟延迟
    time.sleep(random.uniform(0.01, 0.1))

    # 模拟临时失败（如 429/5xx）
    if random.random() < 0.15:
        error_type = random.choice(["timeout", "429", "5xx"])
        latency = int((time.time() - start) * 1000)
        return CallResult(False, None, error_type, latency, 0)

    # 模拟成功响应
    response = f"[mock-llm] answer for: {prompt}"
    latency = int((time.time() - start) * 1000)
    return CallResult(True, response, None, latency, 0)


def call_with_retry(
    prompt: str,
    max_retry: int = 3,
    timeout_ms: int = 5000,
    base_delay_ms: int = 200,
    use_jitter: bool = False,
) -> CallResult:
    """
    带重试的调用
    使用指数退避策略
    """
    last_error = None

    for attempt in range(max_retry + 1):
        result = call_once(prompt, timeout_ms)

        if result.success:
            return CallResult(
                True, result.response, None,
                result.latency_ms, attempt
            )

        last_error = result.error_type

        # 如果还有重试机会，则等待
        if attempt < max_retry:
            # 指数退避
            delay_ms = base_delay_ms * (2 ** attempt)

            # 加入 jitter（随机扰动）
            if use_jitter:
                delay_ms = int(delay_ms * (0.5 + random.random()))

            time.sleep(delay_ms / 1000)

    # 所有重试都失败
    return CallResult(False, None, last_error, 0, max_retry)


def stream_print(text: str) -> None:
    """模拟流式输出"""
    for word in text.split(" "):
        print(word, end=" ", flush=True)
        time.sleep(0.05)
    print()


def main() -> None:
    p = argparse.ArgumentParser(description="LLM API client demo")
    p.add_argument("--mode", choices=["sync", "stream"], default="sync")
    p.add_argument("--prompt", default="hello")
    p.add_argument("--max-retry", type=int, default=3)
    p.add_argument("--timeout-ms", type=int, default=5000)
    p.add_argument("--use-jitter", action="store_true")
    args = p.parse_args()

    print(f"Calling with prompt: {args.prompt}")
    print(f"Max retry: {args.max_retry}, Timeout: {args.timeout_ms}ms")
    print(f"Jitter: {'enabled' if args.use_jitter else 'disabled'}")
    print()

    result = call_with_retry(
        args.prompt,
        max_retry=args.max_retry,
        timeout_ms=args.timeout_ms,
        use_jitter=args.use_jitter,
    )

    if result.success:
        print(f"Success! Latency: {result.latency_ms}ms, Retries: {result.retry_count}")
        if args.mode == "stream":
            print("\nStream output:")
            stream_print(result.response)
        else:
            print(f"\nResponse: {result.response}")
    else:
        print(f"Failed after {result.retry_count} retries")
        print(f"Error type: {result.error_type}")


if __name__ == "__main__":
    main()
```

## 7. 运行命令

```bash
# 同步模式
python api_client_demo.py --mode sync --prompt "hello world"

# 流式模式
python api_client_demo.py --mode stream --prompt "hello world"

# 自定义重试和超时
python api_client_demo.py --max-retry 5 --timeout-ms 3000

# 启用 jitter
python api_client_demo.py --use-jitter
```

### 命令说明

| 命令 | 作用 |
|------|------|
| `--mode sync/stream` | 选择同步或流式输出 |
| `--prompt "text"` | 指定输入 prompt |
| `--max-retry 5` | 设置最大重试次数 |
| `--timeout-ms 3000` | 设置超时时间（毫秒） |
| `--use-jitter` | 启用随机扰动 |

### 预期结果

- 成功时输出响应内容和延迟
- 失败时输出错误类型和重试次数
- 流式模式下逐词输出

## 8. 关键调用说明

| 函数/类 | 作用 |
|---------|------|
| `CallResult` | 结构化调用结果 |
| `call_once()` | 单次调用（可替换为真实 API） |
| `call_with_retry()` | 带重试的可靠性调用 |
| `stream_print()` | 模拟流式输出 |
| 指数退避 | `delay = base * 2^attempt` |
| jitter | `delay = delay * (0.5 + random())` |

## 9. 结果解读

| 输出 | 含义 |
|------|------|
| `Success!` | 调用成功 |
| `Latency: XXms` | 请求延迟 |
| `Retries: N` | 重试次数（0 表示首次成功） |
| `Error type: timeout/429/5xx` | 错误分类 |

## 10. 真实 API 调用模板

将 `call_once` 替换为真实 API 调用：

```python
import os
from openai import OpenAI

def call_real_api(prompt: str, timeout_ms: int = 30000) -> CallResult:
    """真实 API 调用"""
    client = OpenAI(
        api_key=os.environ.get("Ali_BAI_LIAN_API_KEY"),
        base_url=os.environ.get("LLM_BASE_URL", "https://coding.dashscope.aliyuncs.com/v1"),
    )

    start = time.time()

    try:
        response = client.chat.completions.create(
            model="qwen-plus",
            messages=[{"role": "user", "content": prompt}],
            timeout=timeout_ms / 1000,
        )

        latency = int((time.time() - start) * 1000)
        return CallResult(
            True,
            response.choices[0].message.content,
            None,
            latency,
            0,
        )

    except Exception as e:
        latency = int((time.time() - start) * 1000)
        error_type = type(e).__name__
        return CallResult(False, None, error_type, latency, 0)
```

## 11. 作业轨（迁移实现）

新建 `api_client_transfer.py`，必须满足以下要求：

### 11.1 必须完成项

| 要求 | 说明 | 验收标准 |
|------|------|---------|
| timeout 控制 | 请求超时立即失败并记录 | 有超时逻辑 |
| jitter 实现 | 随机扰动，不能只做固定指数退避 | 有 jitter 计算 |
| 失败分布统计 | 按错误类型聚合统计 | 有统计输出 |
| 连续运行 50 次 | 输出失败率报告 | 有完整报告 |

### 11.2 迁移约束

```python
# 迁移版必须新增的功能
class APIClientTransfer:
    def __init__(self, ...):
        self.error_stats = defaultdict(int)  # 新增：错误统计
        self.latencies = []  # 新增：延迟记录

    def run_batch(self, n: int) -> dict:
        """新增：批量运行并统计"""
        ...
```

### 11.3 建议命令

```bash
python api_client_transfer.py --runs 50 --max-retry 4 --timeout-ms 800
```

### 11.4 必交文件

| 文件 | 说明 |
|------|------|
| `api_client_transfer.py` | 迁移实现脚本 |
| `api_failure_rate.md` | 失败率和失败分布统计 |
| `real_api_validation_report.md` | 真实 API 验证结果 |
| `implementation_notes.md` | 说明 retry+jitter 与教学脚本差异 |

## 12. 真实 API 最小验证（强制）

在完成 mock 迁移后，必须切换到真实 API 跑最小验证。

### 12.1 验证要求

| 要求项 | 阈值 | 说明 |
|--------|------|------|
| 真实调用次数 | >= 20 次 | 同一环境、同一报告周期 |
| 成功率 | 必须输出 | 成功次数 / 总次数 |
| 错误分类 | 必须输出 | timeout/429/5xx/其他 |
| 延迟统计 | 必须输出 | P50、P95 |
| 成本样本 | 必须输出 | 或说明估算方法 |

### 12.2 报告模板

`real_api_validation_report.md` 建议结构：

```markdown
# 真实 API 验证报告

## 环境信息
- 模型名: qwen-plus
- 时间窗口: YYYY-MM-DD HH:MM - HH:MM
- 并发设置: 单线程

## 成功率
- 总调用次数: XX
- 成功次数: XX
- 成功率: XX%

## 错误分布表
| 错误类型 | 次数 | 占比 |
|---------|------|------|
| timeout | X | X% |
| 429 | X | X% |
| 5xx | X | X% |
| 其他 | X | X% |

## 延迟统计
- P50: XX ms
- P95: XX ms
- 最大: XX ms

## 成本样本
- 总 input tokens: XX
- 总 output tokens: XX
- 估算成本: $XX

## 结论
...
```

### 12.3 阻塞说明

若当前环境没有 `Ali_BAI_LIAN_API_KEY`：

```markdown
# API 验证阻塞说明

## 阻塞原因
- 无可用 API Key
- 网络限制

## 计划补测时间
YYYY-MM-DD

## 目标环境
- 云服务器 / 本地开发机
- API Key 来源: XXX

## 当前状态
Mock 流程已跑通，待真实环境验证。
```

## 13. 反复制条款

以下情况判定未通过：

| 情况 | 说明 |
|------|------|
| 仅增加 `--max-retry` 参数 | 无结构性改动 |
| 无 timeout 与 jitter 任一项 | 不满足可靠性要求 |
| 只提交 mock 结果 | 无真实 API 验证证据 |

## 14. 验收标准（量化）

- [ ] 连续调用 50 次完成
- [ ] 总失败率 <= 5%
- [ ] 报告包含至少 3 类错误统计
- [ ] 真实 API 验证样本数 >= 20（或提交阻塞说明）
- [ ] 提交 `implementation_notes.md`

## 15. 自检命令

完成本节后，运行以下命令确认达成：

```bash
# 运行迁移脚本
python api_client_transfer.py --runs 50

# 检查输出
cat api_failure_rate.md
cat real_api_validation_report.md
cat implementation_notes.md
```

预期结果：

- 脚本无报错执行 50 次调用
- 失败率报告包含分布统计
- 真实 API 验证报告完整（或有阻塞说明）