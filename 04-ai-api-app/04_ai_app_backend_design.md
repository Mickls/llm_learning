# AI 应用后端设计

## 1. 学习目标

- 把脚本整合成可调用服务
- 实现基础日志与耗时监控

## 2. 学习前准备

```bash
pip install fastapi uvicorn pydantic
```

## 3. 建议目录

```text
app/
  main.py
  services/
    llm_client.py
```

## 4. 创建服务代码

`app/services/llm_client.py`：

```python
import time


def chat(prompt: str) -> str:
    time.sleep(0.03)
    return f"[mock-llm] {prompt}"


def summarize(text: str) -> str:
    short = text[:80].replace("\n", " ")
    return f"summary: {short}..."
```

`app/main.py`：

```python
import json
import time
import uuid
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from app.services.llm_client import chat, summarize

app = FastAPI(title="AI App Demo")
LOG = Path("app.log")


class ChatReq(BaseModel):
    message: str


class SummReq(BaseModel):
    text: str


def write_log(rec: dict) -> None:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


@app.post("/chat")
def chat_api(req: ChatReq):
    t0 = time.time()
    out = chat(req.message)
    elapsed = int((time.time() - t0) * 1000)
    in_tokens = max(1, len(req.message) // 4)
    out_tokens = max(1, len(out) // 4)
    write_log({
        "request_id": str(uuid.uuid4()),
        "path": "/chat",
        "model": "mock-llm",
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
        "estimated_cost": (in_tokens + out_tokens) / 1000 * 0.001,
        "latency_ms": elapsed,
    })
    return {"answer": out, "latency_ms": elapsed}


@app.post("/summarize")
def summarize_api(req: SummReq):
    t0 = time.time()
    out = summarize(req.text)
    elapsed = int((time.time() - t0) * 1000)
    in_tokens = max(1, len(req.text) // 4)
    out_tokens = max(1, len(out) // 4)
    write_log({
        "request_id": str(uuid.uuid4()),
        "path": "/summarize",
        "model": "mock-llm",
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
        "estimated_cost": (in_tokens + out_tokens) / 1000 * 0.001,
        "latency_ms": elapsed,
    })
    return {"summary": out, "latency_ms": elapsed}
```

## 5. 启动与测试

启动：

```bash
uvicorn app.main:app --port 8000
```

测试：

```bash
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d '{"message":"hello"}'
curl -X POST http://127.0.0.1:8000/summarize -H "Content-Type: application/json" -d '{"text":"This is a long text for summarize endpoint."}'
```

## 6. 关键调用说明

- `FastAPI`：快速声明式构建 API
- `BaseModel`：自动校验请求字段
- `write_log`：把关键指标写到 `app.log`，供成本分析脚本使用

## 7. 结果解读

- `/docs` 可访问：服务路由注册成功
- `app.log` 有记录：可观测性链路建立

## 8. 作业轨（迁移实现，要求可观测性闭环）

基于教学代码新建迁移版本：

- `app/main_transfer.py`
- `app/services/llm_client_transfer.py`

必须满足：

1. `/chat` 与 `/summarize` 均回传 `request_id`
2. 至少一个接口增加严格输入约束（长度/必填/字符白名单）
3. 统一错误响应结构（例如 `{"request_id", "error_code", "message"}`）
4. 所有失败请求必须写日志，并带 `request_id` 与 `error_code`

建议执行检查：

```bash
uvicorn app.main_transfer:app --port 8000
```

必交文件：

- `app/main_transfer.py`
- `app/services/llm_client_transfer.py`
- `backend_design_notes.md`
- `implementation_notes.md`（说明接口契约和日志改动）

反复制条款：

- 仅复制教学版 `main.py` 并改路由名，不算通过
- 无统一错误结构或无失败日志记录，判定未通过

## 9. 验收标准（量化）

- 至少 2 个接口可用且返回稳定 JSON
- 错误请求日志覆盖率 >= 95%
- 任意一次错误都可通过 `request_id` 在日志中追踪
