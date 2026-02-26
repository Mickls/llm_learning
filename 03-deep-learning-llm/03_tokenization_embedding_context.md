# Token、Embedding 与上下文窗口

## 1. 学习目标

- 理解 token 计数与成本关系
- 能用脚本统计文本 token 数
- 能优化 prompt 降低 token 开销

## 2. 学习前准备

```bash
pip install tiktoken
```

依赖说明：

- `tiktoken`：常用 tokenizer 库，用来模拟真实 LLM 的 token 计数

## 3. 创建可运行脚本

创建 `count_tokens.py`：

```python
import argparse

import tiktoken


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--text", required=True)
    args = p.parse_args()

    enc = tiktoken.get_encoding("cl100k_base")
    toks = enc.encode(args.text)
    n = len(toks)

    # 示例价格：输入 $0.50 / 1M token
    est_cost = n / 1_000_000 * 0.5
    print(f"token_count={n}")
    print(f"estimated_input_cost_usd={est_cost:.8f}")


if __name__ == "__main__":
    main()
```

关键调用说明：

- `get_encoding("cl100k_base")`：选择常见编码方案
- `enc.encode(text)`：把文本编码成 token id 列表
- `len(toks)`：得到 token 数（计费和上下文控制的核心）

## 4. 运行命令

```bash
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "count_tokens.py"
python count_tokens.py --text "请解释RAG"
```

预期结果：

- 输出 token 数
- 输出输入成本估算

结果解读：

- token 数越大，调用成本和延迟通常越高
- 优化 prompt 的核心是“保留信息密度，减少冗余 token”

## 5. 作业（迁移实现，不能只调用单文本脚本）

新建 `token_batch_cli.py`，要求：

1. 支持文件输入：`--input prompts.txt`（一行一个 prompt）
2. 支持批量统计并输出 markdown 表：`token_batch_report.md`
3. 报告中必须包含：原始 token、优化后 token、下降比例、成本估算
4. 至少 5 条样本，且总体 token 降低比例 >= 20%

建议命令格式：

```bash
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "token_batch_cli.py"
python token_batch_cli.py --input prompts.txt --output token_batch_report.md
```

必交文件：

- `token_batch_cli.py`
- `prompts.txt`（原始）
- `prompts_optimized.txt`（优化后）
- `token_batch_report.md`
- `implementation_notes.md`（说明批处理设计与教学脚本差异）

反复制条款：

- 仅把 `count_tokens.py` 包一层循环但无文件 I/O 与报告输出，不算通过

## 6. 验收标准

- 能在调用前预估 token 成本
- 能用批量报告说明“优化前后收益”
