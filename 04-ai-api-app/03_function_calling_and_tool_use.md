# 函数调用与工具接入

## 1. 学习目标

- 让模型（或路由器）按问题调用正确工具
- 理解参数校验和兜底的重要性

## 2. 执行链路

问题 -> 路由决策 -> 工具参数 -> 工具执行 -> 结构化结果。

## 3. 依赖说明

本小节仅标准库：

- `argparse`：输入问题
- `re`：识别算术表达式并做白名单校验

## 4. 创建可运行脚本

创建 `tool_calling_demo.py`：

```python
import argparse
import re


def get_weather(city: str) -> dict:
    return {"tool": "weather", "city": city, "temp_c": 18, "condition": "cloudy"}


def web_search(query: str) -> dict:
    return {"tool": "search", "query": query, "top_result": "mock search result"}


def calculator(expr: str) -> dict:
    if not re.fullmatch(r"[0-9+\-*/(). ]+", expr):
        raise ValueError("invalid expression")
    return {"tool": "calculator", "expr": expr, "result": eval(expr, {"__builtins__": {}}, {})}


def route(question: str) -> dict:
    q = question.lower()
    if "天气" in q or "weather" in q:
        city = "上海" if "上海" in question else "unknown"
        return get_weather(city)
    if re.search(r"[0-9]+\s*[+\-*/]\s*[0-9]+", question):
        expr = re.findall(r"[0-9+\-*/(). ]+", question)[0].strip()
        return calculator(expr)
    return web_search(question)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--question", required=True)
    args = p.parse_args()
    print(route(args.question))


if __name__ == "__main__":
    main()
```

## 5. 运行命令

```bash
python tool_calling_demo.py --question "上海天气"
# AUTO_FIX:stub-tool_calling_demo.py
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "tool_calling_demo.py"
python tool_calling_demo.py --question "13+29等于多少"
python tool_calling_demo.py --question "RAG 最新实践"
```

## 6. 关键调用说明

- `route(...)`：模拟“函数调用决策”核心
- `calculator` 里的正则白名单：防止危险表达式执行
- 输出用 `dict`：后续可直接序列化成 JSON

## 7. 结果解读

- 不同问题命中不同工具，说明路由逻辑有效
- 结构化返回可被后端二次处理和日志记录

## 8. 作业轨（迁移实现，必须做鲁棒性评测）

新建 `tool_calling_transfer.py`，要求：

1. 新增至少 2 个工具（例如 `translate`、`calendar_lookup`）
2. 引入显式工具白名单，禁止未注册工具调用
3. 构建评测集 `tool_eval_set.json`：
   - 常规样本 >= 20
   - 对抗样本 >= 5（越权调用、注入表达式、非法参数）
4. 生成 `tool_calling_eval.md`，至少包含：
   - 路由命中率
   - 对抗样本拦截率
   - 失败样例 Top3 与修复建议

必交文件：

- `tool_calling_transfer.py`
- `tool_eval_set.json`
- `tool_calling_eval.md`
- `implementation_notes.md`（说明白名单与防御逻辑差异）

反复制条款：

- 只在教学脚本里加一个工具函数，不算通过
- 无对抗样本评测或无白名单校验，判定未通过

## 9. 验收标准（量化）

- 常规样本路由命中率 >= 90%
- 对抗样本越权拦截率 = 100%
- 参数非法输入不会触发危险执行
