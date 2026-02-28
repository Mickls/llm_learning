# Token、Embedding 与上下文窗口

## 1. 学习目标

完成本节后，你应该能：

1. 理解 token 计数与成本的关系
2. 能用脚本统计文本 token 数
3. 能优化 prompt 降低 token 开销
4. 能批量处理并生成统计报告

## 2. 学习前准备

### 2.1 安装依赖

```bash
pip install tiktoken
```

### 2.2 依赖说明

| 包名 | 用途 |
|------|------|
| `tiktoken` | OpenAI 开源的 tokenizer 库，模拟真实 LLM 的 token 计数 |

### 2.3 验证安装

```bash
python -c "import tiktoken; print('tiktoken:', tiktoken.__version__)"
```

## 3. 核心概念

### 3.1 Token 是什么

Token 是 LLM 处理文本的基本单位，一个 token 可以是：

- 一个完整单词（如 "hello"）
- 一个子词（如 "ing" in "playing"）
- 一个字符（如中文字符）
- 特殊标记（如 `<|endoftext|>`）

### 3.2 Tokenization 算法

| 算法 | 特点 | 使用模型 |
|------|------|---------|
| BPE | 合并高频字符对 | GPT-2、GPT-3 |
| WordPiece | 类似 BPE，用 `##` 标记子词 | BERT |
| Unigram | 基于概率的子词分割 | T5、ALBERT |

### 3.3 为什么 Token 计数重要

1. **成本控制**：API 按 token 计费
2. **上下文限制**：模型有最大 token 限制
3. **延迟优化**：token 越少，响应越快

### 3.4 常见模型的上下文窗口

| 模型 | 上下文窗口 |
|------|-----------|
| GPT-3.5 | 4K / 16K |
| GPT-4 | 8K / 32K |
| GPT-4-Turbo | 128K |
| Claude 3 | 200K |

## 4. 实操：Token 计数

### 4.1 创建脚本

创建 `count_tokens.py`：

```python
import argparse
import tiktoken


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--text", required=True, help="Text to count tokens")
    p.add_argument("--encoding", default="cl100k_base", help="Tokenizer encoding")
    args = p.parse_args()

    # 获取编码器
    enc = tiktoken.get_encoding(args.encoding)

    # 编码文本
    toks = enc.encode(args.text)
    n = len(toks)

    # 成本估算（示例：输入 $0.50 / 1M token）
    est_cost = n / 1_000_000 * 0.5

    print(f"text: {args.text}")
    print(f"encoding: {args.encoding}")
    print(f"token_count: {n}")
    print(f"tokens: {toks[:20]}{'...' if len(toks) > 20 else ''}")
    print(f"estimated_input_cost_usd: {est_cost:.8f}")


if __name__ == "__main__":
    main()
```

### 4.2 关键代码说明

| 代码片段 | 作用 |
|---------|------|
| `get_encoding("cl100k_base")` | 选择 GPT-4 使用的编码方案 |
| `enc.encode(text)` | 把文本编码成 token id 列表 |
| `len(toks)` | 得到 token 数（计费和上下文控制的核心） |

### 4.3 运行脚本

```bash
python count_tokens.py --text "请解释RAG"
python count_tokens.py --text "What is Retrieval-Augmented Generation?"
```

预期结果：

- 输出 token 数
- 输出 token id 列表
- 输出成本估算

### 4.4 结果解读

| 现象 | 说明 |
|------|------|
| 中文 token 数较多 | 中文字符通常占用更多 token |
| 英文 token 数较少 | 英文单词通常 1 token = 0.75 word |
| 特殊字符增加 token | 空格、标点也会计入 token |

## 5. 实操：解码 Token

创建 `decode_tokens.py`：

```python
import argparse
import tiktoken


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", required=True, help="Comma-separated token IDs")
    p.add_argument("--encoding", default="cl100k_base")
    args = p.parse_args()

    enc = tiktoken.get_encoding(args.encoding)
    token_ids = [int(t.strip()) for t in args.tokens.split(",")]

    decoded = enc.decode(token_ids)
    print(f"token_ids: {token_ids}")
    print(f"decoded: {decoded}")


if __name__ == "__main__":
    main()
```

运行：

```bash
python decode_tokens.py --tokens "123,456,789"
```

## 6. 自检

```bash
python count_tokens.py --text "Hello, world!"
```

预期结果：输出 token 数（通常为 3-4）。

## 7. 作业（迁移实现）

### 7.1 任务要求

创建 `token_batch_cli.py`，满足以下迁移约束：

| 约束项 | 教学脚本 | 迁移要求 |
|--------|---------|---------|
| 输入方式 | 命令行单文本 | 文件批量输入 |
| 输出方式 | 控制台输出 | Markdown 报告 |
| 功能 | 仅计数 | 优化前后对比 |
| 数据量 | 单条 | 至少 5 条样本 |

### 7.2 功能要求

1. 支持文件输入：`--input prompts.txt`（一行一个 prompt）
2. 支持优化后文件：`--optimized prompts_optimized.txt`
3. 输出 Markdown 表格：`--output token_batch_report.md`
4. 报告必须包含：

| 列名 | 说明 |
|------|------|
| 序号 | 样本编号 |
| 原始 prompt | 完整文本 |
| 原始 token 数 | 计数值 |
| 优化后 prompt | 简化文本 |
| 优化后 token 数 | 计数值 |
| 下降比例 | (原-优)/原 * 100% |
| 成本估算 | 基于示例价格 |

5. 总体 token 降低比例 >= 20%

### 7.3 命令格式

```bash
python token_batch_cli.py \
    --input prompts.txt \
    --optimized prompts_optimized.txt \
    --output token_batch_report.md
```

### 7.4 必交文件

| 文件名 | 说明 |
|--------|------|
| `token_batch_cli.py` | 批量处理脚本 |
| `prompts.txt` | 原始 prompt 列表（至少 5 条） |
| `prompts_optimized.txt` | 优化后 prompt 列表 |
| `token_batch_report.md` | 统计报告 |
| `implementation_notes.md` | 实现说明 |

### 7.5 报告模板

`token_batch_report.md` 建议格式：

```markdown
# Token 批量统计报告

## 概览
- 样本数量: [N]
- 总原始 token: [N]
- 总优化后 token: [N]
- 总体下降比例: [X%]
- 估算成本节省: [$X]

## 详细数据

| 序号 | 原始 prompt | 原始 token | 优化后 prompt | 优化后 token | 下降比例 |
|------|------------|-----------|--------------|-------------|---------|
| 1 | ... | X | ... | Y | Z% |
| ... | ... | ... | ... | ... | ... |

## 优化策略说明
[说明你使用的 prompt 优化策略]
```

### 7.6 反复制条款

以下情况判定未通过：

- 仅把 `count_tokens.py` 包一层循环
- 无文件 I/O 与报告输出
- 无优化前后对比

## 8. Prompt 优化技巧

| 技巧 | 示例 |
|------|------|
| 删除冗余词 | "请帮我解释一下" -> "解释" |
| 使用缩写 | "Retrieval-Augmented Generation" -> "RAG" |
| 合并相似请求 | 多个问题合并为一个结构化请求 |
| 移除格式说明 | "请用列表形式回答" -> 直接输出列表 |

## 9. 常见错误与排查

| 错误现象 | 处理方法 |
|---------|---------|
| 编码不存在 | 使用 `tiktoken.list_encoding_names()` 查看可用编码 |
| 文件编码错误 | 确保文件为 UTF-8 编码 |
| 空行处理异常 | 脚本中跳过空行 |

## 10. 验收标准

- [ ] 能在调用前预估 token 成本
- [ ] 能用批量报告说明优化前后收益
- [ ] 总体 token 降低比例 >= 20%
- [ ] 报告格式规范、数据完整

## 11. 自检命令

完成作业后运行：

```bash
# 检查批量处理脚本
python token_batch_cli.py --help

# 检查输出文件
ls -la token_batch_report.md
cat token_batch_report.md | head -20
```

预期结果：

- 脚本能正常运行
- 报告文件存在且内容完整