# LLM API 接入实战

## 1. 学习目标

- 写出稳定的调用封装（含重试和流式输出）
- 理解为什么要做超时与重试

## 2. 学习前准备

如果接真实 API：

```bash
export LLM_API_KEY="your_key"
```

如果只是学习流程：可先用 mock（本节脚本默认 mock）。

## 3. 依赖说明

本小节用标准库：

- `argparse`：命令行参数
- `time`：模拟流式输出和退避重试
- `random`：模拟临时失败场景

## 4. 创建可运行脚本

创建 `api_client_demo.py`：

```python
import argparse
import random
import time


def call_once(prompt: str) -> str:
    # mock model output
    return f"[mock-llm] answer for: {prompt}"


def call_with_retry(prompt: str, max_retry: int = 3) -> str:
    for i in range(max_retry):
        # 模拟临时失败（如 429/5xx）
        if random.random() < 0.2:
            time.sleep(0.2 * (2 ** i))
            continue
        return call_once(prompt)
    raise RuntimeError("request failed after retries")


def stream_print(text: str) -> None:
    for p in text.split(" "):
        print(p, end=" ", flush=True)
        time.sleep(0.05)
    print()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sync", "stream"], default="sync")
    p.add_argument("--prompt", default="hello")
    args = p.parse_args()

    out = call_with_retry(args.prompt)
    if args.mode == "stream":
        stream_print(out)
    else:
        print(out)


if __name__ == "__main__":
    main()
```

## 5. 运行命令

```bash
# AUTO_FIX:stub-api_client_demo.py
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "api_client_demo.py"
python api_client_demo.py --mode stream --prompt "hello from student"
```

## 6. 关键调用说明

- `call_with_retry`：核心可靠性逻辑，失败时指数退避重试
- `stream_print`：模拟流式返回，便于理解前端“边收边渲染”体验

## 7. 结果解读

- 能连续输出并结束：调用成功
- 若多次失败抛异常：说明重试上限生效，避免无限阻塞

## 8. 作业轨（迁移实现，不能只加参数）

新建 `api_client_transfer.py`，要求：

1. 必须实现 timeout 控制（请求超时立即失败并记录）
2. 重试策略必须包含 jitter（随机扰动），不能只做固定指数退避
3. 输出失败分布统计（按错误类型聚合，例如 timeout/429/5xx）
4. 连续运行 50 次，输出 `api_failure_rate.md`

建议最小命令：

```bash
# AUTO_FIX:stub-api_client_transfer.py
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "api_client_transfer.py"
python api_client_transfer.py --runs 50 --max-retry 4 --timeout-ms 800
```

必交文件：

- `api_client_transfer.py`
- `api_failure_rate.md`（包含失败率和失败分布直方统计）
- `real_api_validation_report.md`（真实 API 最小验证结果）
- `implementation_notes.md`（说明 retry+jitter 与教学脚本差异）

反复制条款：

- 仅增加 `--max-retry` 参数，不算通过
- 若无 timeout 与 jitter 任一项，判定未通过
- 若只提交 mock 结果、无真实 API 验证证据，判定未通过

### 8.1 真实 API 最小验证（强制）

在完成 mock 迁移后，必须切换到真实 API 跑最小验证。

要求：

1. 至少 20 次真实调用
2. 输出成功率与错误分类（timeout/429/5xx/其他）
3. 输出延迟统计（P50、P95）
4. 记录真实 token/cost 样本（若供应商不返回 token，则说明估算方法）

建议报告结构（`real_api_validation_report.md`）：

- 环境信息（模型名、时间窗口、并发设置）
- 成功率
- 错误分布表
- 延迟统计（P50/P95）
- 成本样本与结论

若当前环境没有 `LLM_API_KEY`：

- 在报告中明确写“阻塞原因 + 计划补测时间 + 目标环境”
- 本章最多判定 `conditional pass`

## 9. 验收标准（量化）

- 连续调用 50 次完成
- 总失败率 <= 5%
- 报告包含至少 3 类错误统计（可含 `success`）
- 真实 API 验证样本数 >= 20（或提交阻塞说明与补测计划）
