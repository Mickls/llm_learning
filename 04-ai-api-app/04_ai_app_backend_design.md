# AI 应用后端设计

## 1. 学习目标

完成本节后，你应该能独立完成这些事：

- 把脚本整合成可调用服务
- 实现基础日志与耗时监控
- 设计统一错误响应结构
- 实现失败请求日志闭环

## 2. 架构概览

```
客户端 -> FastAPI 路由 -> 服务层 -> LLM 客户端 -> 日志系统
```

### 各层职责

| 层级 | 职责 | 示例 |
|------|------|------|
| 路由层 | 请求解析、响应格式化 | `/chat`, `/summarize` |
| 服务层 | 业务逻辑、错误处理 | `chat()`, `summarize()` |
| LLM 客户端 | API 调用、重试逻辑 | `call_llm()` |
| 日志系统 | 请求追踪、指标记录 | `app.log` |

## 3. 学习前准备

```bash
pip install fastapi uvicorn pydantic
```

### 依赖说明

| 包 | 用途 |
|---|------|
| `fastapi` | Web 框架 |
| `uvicorn` | ASGI 服务器 |
| `pydantic` | 数据校验 |

## 4. 建议目录结构

```text
app/
  __init__.py
  main.py              # 主入口
  main_transfer.py     # 迁移版主入口
  services/
    __init__.py
    llm_client.py      # LLM 客户端
    llm_client_transfer.py  # 迁移版客户端
```

## 5. 创建服务代码

### 5.1 LLM 客户端

`app/services/llm_client.py`：

```python
import os
import time
from typing import Optional

from openai import OpenAI

def _real_chat_completion(prompt: str, model: str) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY 未设置，无法执行真实调用。")
    client = OpenAI(api_key=api_key, base_url=os.getenv("OPENAI_BASE_URL"))
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content or ""


def _emergency_mock_response(prompt: str) -> str:
    return f"[mock-llm] {prompt}"


def chat(prompt: str, model: str = "gpt-4o-mini", provider: str = "real") -> dict:
    """
    调用 LLM 进行对话
    返回包含响应和元数据的字典
    """
    start = time.time()

    # 默认真实调用，仅在 provider=mock 或真实链路失败时回退
    if provider == "mock":
        time.sleep(0.03)
        response = _emergency_mock_response(prompt)
        model_name = "mock-llm"
    else:
        try:
            response = _real_chat_completion(prompt, model)
            model_name = model
        except Exception as e:
            print(f"[WARN] real chat failed, fallback to mock: {e}")
            response = _emergency_mock_response(prompt)
            model_name = "mock-llm"

    latency_ms = int((time.time() - start) * 1000)

    return {
        "response": response,
        "latency_ms": latency_ms,
        "model": model_name,
        "input_tokens": max(1, len(prompt) // 4),
        "output_tokens": max(1, len(response) // 4),
    }


def summarize(text: str, model: str = "gpt-4o-mini", provider: str = "real") -> dict:
    """
    调用 LLM 进行摘要
    """
    start = time.time()

    # 输入截断
    short = text[:200].replace("\n", " ")
    if provider == "mock":
        response = f"summary: {short}..."
        model_name = "mock-llm"
    else:
        prompt = f"请总结以下文本，输出 3-5 句话：\n\n{short}"
        try:
            response = _real_chat_completion(prompt, model)
            model_name = model
        except Exception as e:
            print(f"[WARN] real summarize failed, fallback to mock: {e}")
            response = f"summary: {short}..."
            model_name = "mock-llm"
    latency_ms = int((time.time() - start) * 1000)

    return {
        "response": response,
        "latency_ms": latency_ms,
        "model": model_name,
        "input_tokens": max(1, len(text) // 4),
        "output_tokens": max(1, len(response) // 4),
    }
```

### 5.2 主服务

`app/main.py`：

```python
import json
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.services.llm_client import chat, summarize

app = FastAPI(title="AI App Demo", version="1.0.0")
LOG = Path("app.log")


# ============ 请求模型 ============

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)


class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)


# ============ 错误响应模型 ============

class ErrorResponse(BaseModel):
    request_id: str
    error_code: str
    message: str


# ============ 日志工具 ============

def write_log(record: dict) -> None:
    """写入结构化日志"""
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def create_request_id() -> str:
    """生成请求 ID"""
    return str(uuid.uuid4())[:8]


# ============ 异常处理 ============

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """统一 HTTP 异常处理"""
    request_id = create_request_id()

    # 写入错误日志
    write_log({
        "request_id": request_id,
        "path": str(request.url.path),
        "method": request.method,
        "status_code": exc.status_code,
        "error_code": f"HTTP_{exc.status_code}",
        "message": str(exc.detail),
        "timestamp": time.time(),
    })

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "request_id": request_id,
            "error_code": f"HTTP_{exc.status_code}",
            "message": str(exc.detail),
        }
    )


# ============ API 路由 ============

@app.post("/chat")
def chat_api(req: ChatRequest):
    """对话接口"""
    request_id = create_request_id()

    try:
        result = chat(req.message)

        # 计算估算成本
        cost = (result["input_tokens"] + result["output_tokens"]) / 1000 * 0.001

        # 写入成功日志
        write_log({
            "request_id": request_id,
            "path": "/chat",
            "method": "POST",
            "model": result["model"],
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "estimated_cost": cost,
            "latency_ms": result["latency_ms"],
            "status": "success",
        })

        return {
            "request_id": request_id,
            "answer": result["response"],
            "latency_ms": result["latency_ms"],
        }

    except Exception as e:
        # 写入失败日志
        write_log({
            "request_id": request_id,
            "path": "/chat",
            "method": "POST",
            "error_code": "INTERNAL_ERROR",
            "message": str(e),
            "status": "error",
        })

        raise HTTPException(status_code=500, detail=str(e))


@app.post("/summarize")
def summarize_api(req: SummarizeRequest):
    """摘要接口"""
    request_id = create_request_id()

    try:
        result = summarize(req.text)

        cost = (result["input_tokens"] + result["output_tokens"]) / 1000 * 0.001

        write_log({
            "request_id": request_id,
            "path": "/summarize",
            "method": "POST",
            "model": result["model"],
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "estimated_cost": cost,
            "latency_ms": result["latency_ms"],
            "status": "success",
        })

        return {
            "request_id": request_id,
            "summary": result["response"],
            "latency_ms": result["latency_ms"],
        }

    except Exception as e:
        write_log({
            "request_id": request_id,
            "path": "/summarize",
            "method": "POST",
            "error_code": "INTERNAL_ERROR",
            "message": str(e),
            "status": "error",
        })

        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health_check():
    """健康检查接口"""
    return {"status": "healthy"}


# ============ 启动入口 ============

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

## 6. 启动与测试

### 6.1 启动服务

```bash
# 方式 1：直接运行
python -m app.main

# 方式 2：使用 uvicorn
uvicorn app.main:app --port 8000 --reload

# 方式 3：后台运行
uvicorn app.main:app --port 8000 &
```

### 6.2 测试接口

```bash
# 对话接口
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "hello"}'

# 摘要接口
curl -X POST http://127.0.0.1:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{"text": "This is a long text for summarize endpoint."}'

# 健康检查
curl http://127.0.0.1:8000/health

# 查看文档
open http://127.0.0.1:8000/docs
```

### 6.3 测试错误处理

```bash
# 测试参数校验（空消息）
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": ""}'

# 测试参数校验（超长消息）
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "a" * 5000}'
```

## 7. 关键调用说明

| 组件 | 作用 |
|------|------|
| `FastAPI` | 快速声明式构建 API |
| `BaseModel` | 自动校验请求字段 |
| `Field` | 字段约束（长度、必填） |
| `write_log` | 写结构化日志 |
| `HTTPException` | 统一异常处理 |
| `request_id` | 请求追踪标识 |

## 8. 结果解读

### 8.1 成功响应

```json
{
  "request_id": "a1b2c3d4",
  "answer": "你好，这里是接口返回的示例内容。",
  "latency_ms": 30
}
```

### 8.2 错误响应

```json
{
  "request_id": "e5f6g7h8",
  "error_code": "HTTP_422",
  "message": "Validation error"
}
```

### 8.3 日志格式

```json
{
  "request_id": "a1b2c3d4",
  "path": "/chat",
  "model": "gpt-4o-mini",
  "input_tokens": 10,
  "output_tokens": 5,
  "estimated_cost": 0.000015,
  "latency_ms": 30,
  "status": "success"
}
```

## 9. 作业轨（迁移实现）

基于教学代码新建迁移版本：

- `app/main_transfer.py`
- `app/services/llm_client_transfer.py`

### 9.1 必须完成项

| 要求 | 说明 | 验收标准 |
|------|------|---------|
| request_id 回传 | 所有接口返回 request_id | 响应有字段 |
| 严格输入约束 | 长度/必填/字符白名单 | 有校验逻辑 |
| 统一错误结构 | `{"request_id", "error_code", "message"}` | 格式一致 |
| 失败日志记录 | 所有失败请求写日志 | 日志覆盖率 >= 95% |

### 9.2 迁移约束

```python
# 迁移版必须新增的校验
class ChatRequestTransfer(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)

    @field_validator('message')
    @classmethod
    def validate_message(cls, v: str) -> str:
        # 新增：字符白名单校验
        if not re.match(r'^[\w\s\u4e00-\u9fff.,!?-]+$', v):
            raise ValueError('message contains invalid characters')
        return v.strip()
```

### 9.3 建议命令

```bash
uvicorn app.main_transfer:app --port 8000
```

### 9.4 必交文件

| 文件 | 说明 |
|------|------|
| `app/main_transfer.py` | 迁移版主服务 |
| `app/services/llm_client_transfer.py` | 迁移版客户端 |
| `backend_design_notes.md` | 后端设计说明 |
| `implementation_notes.md` | 接口契约和日志改动说明 |

## 10. 反复制条款

以下情况判定未通过：

| 情况 | 说明 |
|------|------|
| 仅复制教学版 `main.py` 并改路由名 | 无结构性改动 |
| 无统一错误结构 | 不满足规范化要求 |
| 无失败日志记录 | 不满足可观测性要求 |

## 11. 验收标准（量化）

- [ ] 至少 2 个接口可用且返回稳定 JSON
- [ ] 错误请求日志覆盖率 >= 95%
- [ ] 任意一次错误都可通过 `request_id` 在日志中追踪
- [ ] 所有接口返回 `request_id`
- [ ] 提交 `implementation_notes.md`

## 12. 自检命令

完成本节后，运行以下命令确认达成：

```bash
# 启动服务
uvicorn app.main_transfer:app --port 8000 &

# 测试接口
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d '{"message":"test"}'
curl -X POST http://127.0.0.1:8000/summarize -H "Content-Type: application/json" -d '{"text":"test text"}'

# 检查日志
cat app.log | head -20

# 检查文档
cat backend_design_notes.md
cat implementation_notes.md
```

预期结果：

- 服务正常启动
- 所有接口返回 JSON
- 日志包含 request_id
- 错误请求有日志记录
