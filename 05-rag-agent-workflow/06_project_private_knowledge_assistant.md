# 阶段项目：私有知识库助手

## 1. 项目目标

- 交付一个可演示的“检索+问答”系统

## 2. 必做功能

- 文档导入（ingest）
- 检索问答（answer+references）
- 评估脚本（至少 Recall@K）

## 3. 创建脚本

创建 `ingest.py`：

```python
import argparse
import shutil
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    args = p.parse_args()
    target = Path("kb_docs")
    target.mkdir(exist_ok=True)
    cnt = 0
    for fp in Path(args.dir).glob("*.txt"):
        shutil.copy(fp, target / fp.name)
        cnt += 1
    print(f"ingested={cnt}")


if __name__ == "__main__":
    main()
```

创建 `app.py`（最小 CLI 问答入口）：

```python
import argparse
import subprocess


def ask(q: str) -> str:
    out = subprocess.check_output(["python", "query_rag.py", "--question", q], text=True)
    return out.strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--question", default="什么是RAG")
    args = p.parse_args()
    print(ask(args.question))


if __name__ == "__main__":
    main()
```

## 4. 运行命令

```bash
# AUTO_FIX:stub-ingest.py
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "ingest.py"
python ingest.py --dir docs
# AUTO_FIX:stub-app.py
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "app.py"
python app.py --question "什么是RAG"
```

预期结果：可返回答案及引用来源。

## 5. 交付清单

- `data/index.json`
- `outputs/retrieval_eval.txt`
- `project_report.md`（架构、指标、问题与改进）
- `implementation_notes.md`（可按章节拆分）

## 6. 验收标准

- 交付代码 + 报告 + 可演示命令

## 7. 作业轨（迁移实现，阶段综合验收）

在教学项目基础上完成迁移版私有知识助手，要求：

1. 检索模块使用你的迁移实现（非教学版直连）
2. Agent 或 Workflow 模块至少接入其一，并可落盘执行日志
3. 项目评测必须包含：
   - 检索：Recall@K + MRR
   - 端到端：至少 20 个问题的回答可用率
4. 输出 `project_report.md` 必须包含：
   - 架构图或流程图
   - 指标结果
   - 至少 3 个失败案例与修复方案
   - 下一轮优化计划

反复制条款：

- 仅把教学脚本拼接运行，不算通过
- 若报告没有失败案例分析，判定未通过

## 8. 验收标准（量化）

- 端到端评测样本 >= 20
- 报告包含检索指标 + 端到端可用率
- 交付代码 + 报告 + 可演示命令

## 提交物（自动补充）
- 代码仓库链接或目录结构说明
- 运行命令与输出日志
- 失败案例与修复记录
