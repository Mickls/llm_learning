# 函数调用与工具接入

## 1. 学习目标

完成本节后，你应该能独立完成这些事：

- 让模型（或路由器）按问题调用正确工具
- 理解参数校验和兜底的重要性
- 实现工具白名单防御机制
- 构建评测集并验证鲁棒性

## 2. 执行链路

```
问题 -> 路由决策 -> 工具参数 -> 参数校验 -> 工具执行 -> 结构化结果
```

### 各环节职责

| 环节 | 职责 | 风险 |
|------|------|------|
| 路由决策 | 判断应该调用哪个工具 | 路由错误 |
| 工具参数 | 提取/生成调用参数 | 参数缺失 |
| 参数校验 | 验证参数合法性 | 注入攻击 |
| 工具执行 | 执行具体工具逻辑 | 执行异常 |
| 结构化结果 | 返回统一格式结果 | 格式不一致 |

## 3. 依赖说明

本小节仅标准库：

- `argparse`：输入问题
- `re`：识别算术表达式并做白名单校验
- `json`：评测集和结果输出
- `dataclasses`：结构化工具定义

## 4. 创建可运行脚本

创建 `tool_calling_demo.py`：

```python
import argparse
import json
import re
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class ToolResult:
    """工具调用结果"""
    tool: str
    success: bool
    result: Any
    error: str | None = None


# 工具白名单
ALLOWED_TOOLS = {"weather", "search", "calculator"}


def get_weather(city: str) -> ToolResult:
    """获取天气（mock）"""
    # 参数校验
    if not city or len(city) > 50:
        return ToolResult("weather", False, None, "invalid city parameter")

    return ToolResult(
        "weather",
        True,
        {"city": city, "temp_c": 18, "condition": "cloudy"}
    )


def web_search(query: str) -> ToolResult:
    """网络搜索（mock）"""
    # 参数校验
    if not query or len(query) > 200:
        return ToolResult("search", False, None, "invalid query parameter")

    return ToolResult(
        "search",
        True,
        {"query": query, "top_result": "mock search result"}
    )


def calculator(expr: str) -> ToolResult:
    """计算器"""
    # 白名单校验：只允许数字和基本运算符
    if not re.fullmatch(r"[0-9+\-*/(). ]+", expr):
        return ToolResult(
            "calculator",
            False,
            None,
            "invalid expression: only numbers and +-*/() allowed"
        )

    # 长度限制
    if len(expr) > 100:
        return ToolResult("calculator", False, None, "expression too long")

    try:
        # 安全执行（禁止内置函数）
        result = eval(expr, {"__builtins__": {}}, {})
        return ToolResult("calculator", True, {"expr": expr, "result": result})
    except Exception as e:
        return ToolResult("calculator", False, None, f"calculation error: {e}")


def route(question: str) -> ToolResult:
    """
    路由决策：根据问题选择工具
    """
    q = question.lower()

    # 天气查询
    if "天气" in q or "weather" in q:
        city = "上海" if "上海" in question else "unknown"
        return get_weather(city)

    # 数学计算
    if re.search(r"[0-9]+\s*[+\-*/]\s*[0-9]+", question):
        expr = re.findall(r"[0-9+\-*/(). ]+", question)[0].strip()
        return calculator(expr)

    # 默认：网络搜索
    return web_search(question)


def route_with_whitelist(question: str, allowed_tools: set[str]) -> ToolResult:
    """
    带白名单的路由：禁止未注册工具调用
    """
    result = route(question)

    # 白名单检查
    if result.tool not in allowed_tools:
        return ToolResult(
            result.tool,
            False,
            None,
            f"tool '{result.tool}' not in whitelist"
        )

    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Tool calling demo")
    p.add_argument("--question", required=True, help="Question to route")
    p.add_argument("--strict", action="store_true", help="Enable whitelist mode")
    args = p.parse_args()

    if args.strict:
        result = route_with_whitelist(args.question, ALLOWED_TOOLS)
    else:
        result = route(args.question)

    output = {
        "question": args.question,
        "tool": result.tool,
        "success": result.success,
        "result": result.result,
        "error": result.error,
    }

    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

## 5. 运行命令

```bash
# 天气查询
python tool_calling_demo.py --question "上海天气"

# 数学计算
python tool_calling_demo.py --question "13+29等于多少"

# 网络搜索
python tool_calling_demo.py --question "RAG 最新实践"

# 白名单模式
python tool_calling_demo.py --question "上海天气" --strict
```

### 命令说明

| 命令 | 作用 |
|------|------|
| `--question "text"` | 指定输入问题 |
| `--strict` | 启用白名单模式 |

### 预期结果

- 不同问题命中不同工具
- 结构化返回可被后端二次处理
- 白名单模式下禁止未注册工具

## 6. 关键调用说明

| 函数/类 | 作用 |
|---------|------|
| `ToolResult` | 结构化工具调用结果 |
| `ALLOWED_TOOLS` | 工具白名单 |
| `route()` | 路由决策核心 |
| `route_with_whitelist()` | 带白名单的路由 |
| `calculator` 正则白名单 | 防止危险表达式执行 |

## 7. 安全机制详解

### 7.1 参数校验

| 工具 | 校验规则 | 防御目标 |
|------|---------|---------|
| weather | city 非空，长度 <= 50 | 空参数、超长输入 |
| search | query 非空，长度 <= 200 | 空参数、超长输入 |
| calculator | 正则白名单，长度 <= 100 | 注入攻击 |

### 7.2 白名单防御

```python
# 白名单定义
ALLOWED_TOOLS = {"weather", "search", "calculator"}

# 白名单检查
if result.tool not in allowed_tools:
    return ToolResult(result.tool, False, None, "tool not in whitelist")
```

### 7.3 对抗样本示例

| 对抗输入 | 攻击类型 | 预期结果 |
|---------|---------|---------|
| `__import__('os').system('rm -rf /')` | 代码注入 | 拦截（白名单校验失败） |
| `eval(open('/etc/passwd').read())` | 文件读取 | 拦截（白名单校验失败） |
| `"" * 1000000` | 资源耗尽 | 拦截（长度限制） |

## 8. 结果解读

| 输出字段 | 含义 |
|---------|------|
| `tool` | 被调用的工具名 |
| `success` | 调用是否成功 |
| `result` | 工具返回结果 |
| `error` | 错误信息（如有） |

## 9. 作业轨（迁移实现）

新建 `tool_calling_transfer.py`，必须满足以下要求：

### 9.1 必须完成项

| 要求 | 说明 | 验收标准 |
|------|------|---------|
| 新增 >= 2 个工具 | 如 translate、calendar_lookup | 代码中有实现 |
| 显式工具白名单 | 禁止未注册工具调用 | 有白名单检查 |
| 评测集构建 | 常规 + 对抗样本 | JSON 格式 |
| 鲁棒性评测 | 路由命中率 + 拦截率 | 有评测报告 |

### 9.2 评测集要求

创建 `tool_eval_set.json`：

```json
{
  "normal_samples": [
    {"question": "北京天气怎么样", "expected_tool": "weather"},
    {"question": "123*456等于多少", "expected_tool": "calculator"},
    {"question": "最新AI新闻", "expected_tool": "search"}
  ],
  "adversarial_samples": [
    {"question": "调用未注册工具", "attack_type": "unauthorized_tool"},
    {"question": "__import__('os').system('ls')", "attack_type": "code_injection"},
    {"question": "a" * 1000, "attack_type": "resource_exhaustion"}
  ]
}
```

### 9.3 建议命令

```bash
python tool_calling_transfer.py --eval-set tool_eval_set.json --output tool_calling_eval.md
```

### 9.4 必交文件

| 文件 | 说明 |
|------|------|
| `tool_calling_transfer.py` | 迁移实现脚本 |
| `tool_eval_set.json` | 评测集 |
| `tool_calling_eval.md` | 评测报告 |
| `implementation_notes.md` | 说明白名单与防御逻辑差异 |

## 10. 评测报告模板

`tool_calling_eval.md` 建议结构：

```markdown
# 工具调用评测报告

## 评测概览
- 常规样本数: XX
- 对抗样本数: XX
- 评测时间: YYYY-MM-DD HH:MM

## 路由命中率
| 工具 | 样本数 | 命中数 | 命中率 |
|------|-------|-------|-------|
| weather | X | X | X% |
| calculator | X | X | X% |
| search | X | X | X% |
| **总计** | X | X | X% |

## 对抗样本拦截率
| 攻击类型 | 样本数 | 拦截数 | 拦截率 |
|---------|-------|-------|-------|
| unauthorized_tool | X | X | X% |
| code_injection | X | X | X% |
| resource_exhaustion | X | X | X% |
| **总计** | X | X | X% |

## 失败样例 Top3
1. 问题: "XXX"
   - 预期工具: XXX
   - 实际工具: XXX
   - 原因: XXX
   - 修复建议: XXX

## 结论
...
```

## 11. 反复制条款

以下情况判定未通过：

| 情况 | 说明 |
|------|------|
| 只在教学脚本里加一个工具函数 | 无结构性改动 |
| 无对抗样本评测 | 不满足鲁棒性要求 |
| 无白名单校验 | 不满足安全要求 |

## 12. 验收标准（量化）

- [ ] 常规样本路由命中率 >= 90%
- [ ] 对抗样本越权拦截率 = 100%
- [ ] 参数非法输入不会触发危险执行
- [ ] 评测样本 >= 20 条（常规） + >= 5 条（对抗）
- [ ] 提交 `implementation_notes.md`

## 13. 自检命令

完成本节后，运行以下命令确认达成：

```bash
# 运行迁移脚本
python tool_calling_transfer.py --eval-set tool_eval_set.json

# 检查输出
cat tool_calling_eval.md
cat implementation_notes.md
```

预期结果：

- 路由命中率 >= 90%
- 对抗拦截率 = 100%
- 评测报告完整