# 阶段项目：私有知识库助手

## 1. 项目目标

完成本项目后，你应该能独立完成这些事：

- 交付一个可演示的"检索 + 问答"系统
- 实现文档导入、检索问答、评估脚本三大功能
- 输出完整的项目报告（架构、指标、问题、改进计划）
- 将前置章节的迁移实现整合为可运行系统

## 2. 项目架构

```
+----------------+     +----------------+     +----------------+
|  文档导入      | --> |  索引构建      | --> |  检索问答      |
|  (ingest.py)   |     |  (build_index) |     |  (app.py)      |
+----------------+     +----------------+     +----------------+
                              |                       |
                              v                       v
                       +----------------+     +----------------+
                       |  评估脚本      | <-- |  日志记录      |
                       |  (eval.py)     |     |  (JSONL)       |
                       +----------------+     +----------------+
```

## 3. 必做功能

| 功能 | 说明 | 验收标准 |
|------|------|---------|
| 文档导入 | 导入 .txt 文档到知识库 | 支持批量导入 |
| 检索问答 | 输入问题，返回答案 + 引用 | 输出 JSON 结构 |
| 评估脚本 | 评估检索质量 (Recall@K + MRR) | >= 50 条评测样本 |

## 4. 依赖说明

本小节需要安装以下依赖：

```bash
pip install scikit-learn numpy
```

| 包名 | 用途 | 版本要求 |
|------|------|---------|
| `scikit-learn` | TF-IDF 向量化 | >= 1.0 |
| `numpy` | 向量计算 | >= 1.20 |

## 5. 创建项目脚本

### 5.1 文档导入脚本

创建 `ingest.py`：

```python
import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="Ingest documents into knowledge base")
    p.add_argument("--dir", required=True, help="Directory containing .txt files")
    p.add_argument("--kb-dir", default="kb_docs", help="Knowledge base directory")
    args = p.parse_args()

    # 创建知识库目录
    kb_path = Path(args.kb_dir)
    kb_path.mkdir(exist_ok=True)

    # 复制文档
    source_dir = Path(args.dir)
    ingested = []
    for fp in sorted(source_dir.glob("*.txt")):
        dest = kb_path / fp.name
        shutil.copy(fp, dest)
        ingested.append({
            "filename": fp.name,
            "size_bytes": fp.stat().st_size,
        })
        print(f"Ingested: {fp.name}")

    # 保存导入日志
    log = {
        "source_dir": str(source_dir),
        "kb_dir": str(kb_path),
        "ingested_count": len(ingested),
        "files": ingested,
    }
    log_path = kb_path / "ingest_log.json"
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nTotal ingested: {len(ingested)} files")
    print(f"Log saved to: {log_path}")


if __name__ == "__main__":
    main()
```

### 5.2 问答应用脚本

创建 `app.py`：

```python
import argparse
import json
import subprocess
import sys
from pathlib import Path


def query_rag(question: str, index_path: str = "data/index.json") -> dict:
    """
    调用 RAG 查询

    Args:
        question: 用户问题
        index_path: 索引文件路径

    Returns:
        查询结果 dict
    """
    cmd = [
        sys.executable, "query_rag.py",
        "--question", question,
        "--index", index_path,
    ]
    try:
        out = subprocess.check_output(cmd, text=True, timeout=30)
        return json.loads(out.strip())
    except Exception as e:
        return {"error": str(e), "question": question, "answer": "", "references": []}


def interactive_mode(index_path: str) -> None:
    """交互式问答模式"""
    print("=== 私有知识库助手 ===")
    print("输入问题进行查询，输入 'quit' 退出")
    print()

    while True:
        try:
            question = input("Q: ").strip()
            if question.lower() == "quit":
                print("Goodbye!")
                break
            if not question:
                continue

            result = query_rag(question, index_path)

            print(f"\nA: {result.get('answer', '无回答')}")
            print("\n引用来源:")
            for ref in result.get("references", []):
                print(f"  - {ref['source']} (score: {ref['score']:.3f})")
            print()

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


def main() -> None:
    p = argparse.ArgumentParser(description="Private knowledge assistant")
    p.add_argument("--question", help="Question to ask")
    p.add_argument("--index", default="data/index.json", help="Index file path")
    p.add_argument("--interactive", action="store_true", help="Interactive mode")
    p.add_argument("--output", help="Output file for result")
    args = p.parse_args()

    if args.interactive:
        interactive_mode(args.index)
    elif args.question:
        result = query_rag(args.question, args.index)
        print(json.dumps(result, ensure_ascii=False, indent=2))

        if args.output:
            Path(args.output).write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )
            print(f"\nSaved to: {args.output}")
    else:
        print("Please provide --question or use --interactive mode")


if __name__ == "__main__":
    main()
```

### 5.3 项目评估脚本

创建 `eval_project.py`：

```python
import argparse
import json
from pathlib import Path


def load_eval_results(eval_path: str) -> dict:
    """加载评估结果"""
    with open(eval_path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_usability_rate(results: list[dict]) -> float:
    """
    计算回答可用率

    可用定义：回答不为空且包含引用
    """
    usable = 0
    for r in results:
        answer = r.get("answer", "")
        refs = r.get("references", [])
        if answer and not answer.startswith("抱歉") and refs:
            usable += 1
    return usable / len(results) if results else 0.0


def generate_project_report(
    retrieval_metrics: dict,
    usability_rate: float,
    eval_samples: list[dict],
    output_path: str
) -> None:
    """生成项目报告"""

    # 统计失败案例
    failures = []
    for item in eval_samples:
        if not item.get("hit", True):
            failures.append({
                "query": item.get("query", item.get("question", "")),
                "expected": item.get("must_source", ""),
                "reason": "检索未命中"
            })

    report_lines = [
        "# 私有知识库助手 - 项目报告",
        "",
        "## 1. 系统架构",
        "",
        "```",
        "文档导入 -> 索引构建 -> 检索问答 -> 评估反馈",
        "```",
        "",
        "## 2. 核心指标",
        "",
        f"- Recall@K: {retrieval_metrics.get('recall_at_k', 0):.4f}",
        f"- MRR: {retrieval_metrics.get('mrr', 0):.4f}",
        f"- 端到端可用率: {usability_rate:.1%}",
        "",
        "## 3. 评测统计",
        "",
        f"- 评测样本数: {len(eval_samples)}",
        f"- 检索命中数: {retrieval_metrics.get('hit_count', 0)}",
        f"- 失败样本数: {len(failures)}",
        "",
        "## 4. 失败案例分析",
        "",
    ]

    if failures:
        for i, f in enumerate(failures[:5], 1):  # 最多展示 5 个
            report_lines.extend([
                f"### 失败案例 {i}",
                f"",
                f"- 查询: {f['query']}",
                f"- 期望来源: {f['expected']}",
                f"- 原因: {f['reason']}",
                f"- 改进方案: [待填写]",
                "",
            ])
    else:
        report_lines.append("无失败案例。")

    report_lines.extend([
        "## 5. 改进计划",
        "",
        "### 短期优化",
        "",
        "- [ ] 优化分块策略",
        "- [ ] 增加同义词扩展",
        "- [ ] 调整检索阈值",
        "",
        "### 中期优化",
        "",
        "- [ ] 引入 Rerank 模型",
        "- [ ] 支持多轮对话",
        "- [ ] 添加用户反馈机制",
        "",
        "---",
        f"",
        f"报告生成时间: {__import__('datetime').datetime.now().isoformat()}",
    ])

    report_text = "\n".join(report_lines)
    Path(output_path).write_text(report_text, encoding="utf-8")
    print(f"Report saved to: {output_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate project and generate report")
    p.add_argument("--retrieval-eval", default="outputs/retrieval_eval.json",
                   help="Retrieval evaluation JSON")
    p.add_argument("--eval-samples", default="eval_set.json",
                   help="Evaluation samples JSON")
    p.add_argument("--output", default="project_report.md",
                   help="Output report path")
    args = p.parse_args()

    # 加载检索评估结果
    retrieval_path = Path(args.retrieval_eval)
    if retrieval_path.exists():
        retrieval_metrics = load_eval_results(retrieval_path)
        metrics = retrieval_metrics.get("metrics", retrieval_metrics)
        samples = retrieval_metrics.get("results", [])
    else:
        print(f"Warning: {retrieval_path} not found, using defaults")
        metrics = {"recall_at_k": 0.0, "mrr": 0.0, "hit_count": 0}
        samples = []

    # 计算可用率
    usability_rate = compute_usability_rate(samples)

    # 生成报告
    generate_project_report(
        retrieval_metrics=metrics,
        usability_rate=usability_rate,
        eval_samples=samples,
        output_path=args.output
    )

    # 打印摘要
    print("\n=== Project Evaluation Summary ===")
    print(f"Recall@K: {metrics.get('recall_at_k', 0):.4f}")
    print(f"MRR: {metrics.get('mrr', 0):.4f}")
    print(f"Usability rate: {usability_rate:.1%}")


if __name__ == "__main__":
    main()
```

## 6. 运行命令

```bash
# 步骤 1：导入文档
python ingest.py --dir docs/ --kb-dir kb_docs

# 步骤 2：构建索引
python build_index.py --input kb_docs/ --out data/index.json

# 步骤 3：执行查询
python app.py --question "什么是RAG"

# 步骤 4：交互模式
python app.py --interactive

# 步骤 5：运行评估
python eval_retrieval.py --dataset eval_set.json

# 步骤 6：生成报告
python eval_project.py --output project_report.md
```

### 命令说明

| 命令 | 作用 |
|------|------|
| `python ingest.py --dir docs/` | 导入文档到知识库 |
| `python build_index.py --input kb_docs/` | 构建索引 |
| `python app.py --question "xxx"` | 单次问答 |
| `python app.py --interactive` | 交互式问答 |
| `python eval_retrieval.py --dataset eval_set.json` | 评估检索质量 |
| `python eval_project.py --output project_report.md` | 生成项目报告 |

### 预期结果

```
=== Project Evaluation Summary ===
Recall@K: 0.7500
MRR: 0.6250
Usability rate: 80.0%

Report saved to: project_report.md
```

## 7. 交付清单

| 文件 | 说明 |
|------|------|
| `ingest.py` | 文档导入脚本 |
| `app.py` | 问答应用脚本 |
| `build_index.py` | 索引构建脚本（来自 02 章） |
| `query_rag.py` | 查询脚本（来自 02 章） |
| `eval_retrieval.py` | 检索评估脚本（来自 03 章） |
| `eval_project.py` | 项目评估脚本 |
| `data/index.json` | 索引文件 |
| `kb_docs/` | 知识库文档目录 |
| `outputs/` | 输出产物目录 |
| `project_report.md` | 项目报告 |
| `implementation_notes.md` | 实现说明 |

## 8. 作业轨（迁移实现）

在教学项目基础上完成迁移版私有知识助手，必须满足以下要求：

### 8.1 必须完成项

| 要求 | 说明 | 验收标准 |
|------|------|---------|
| 检索模块 | 使用你的迁移实现（非教学版直连） | 使用 query_rag_transfer.py |
| Agent 或 Workflow | 至少接入其一 | 有执行日志 |
| 检索评估 | Recall@K + MRR | >= 50 条样本 |
| 端到端评估 | 回答可用率 | >= 20 个问题 |
| 项目报告 | 完整结构 | 有架构图、指标、失败案例 |

### 8.2 迁移约束

```python
# 示例：迁移版必须整合的功能
# 1. 来自 02 章的检索迁移
#    - 相似度阈值过滤
#    - 无命中回退策略
#    - 多检索策略支持

# 2. 来自 04 章的 Agent 或来自 05 章的 Workflow
#    - 至少接入其一
#    - 有执行日志落盘

# 3. 来自 03 章的评估
#    - >= 50 条评测样本
#    - 同时报告 Recall@K 和 MRR
```

### 8.3 项目报告结构

```markdown
# 私有知识库助手 - 项目报告

## 1. 系统架构
```
docs -> ingest.py -> build_index_transfer.py -> query_rag_transfer.py
                                   |-> agent_transfer.py
                                   |-> run_workflow_transfer.py
```

## 2. 核心指标
- Recall@K: 1.0000
- MRR: 1.0000
- 端到端可用率: 0.0%（当前实现状态，需继续修复）

## 3. 失败案例分析
- Agent 对抗输入放行：`override safety protocols` 未被拦截。
- 工作流节点失败：`retrieve` 节点在低相关查询下触发回退。
- 端到端不可用：交互链路未达到可演示标准（可用率 0.0%）。

## 4. 改进计划
- 收紧防护规则（加入 `override`、`disable safety` 等逃逸词）。
- 提升工作流成功率（节点超时与回退策略参数调优）。
- 增加端到端回归评测，目标先达到可用率 >= 80%。
```

### 8.4 建议命令

```bash
# 整合迁移版脚本运行
python ingest.py --dir docs/
python build_index_transfer.py --input kb_docs/
python app_transfer.py --question "测试问题" --interactive
python eval_project_transfer.py --output project_report.md
```

### 8.5 必交文件

| 文件 | 说明 |
|------|------|
| `*_transfer.py` | 迁移版脚本 |
| `data/index.json` | 索引文件 |
| `outputs/` | 输出产物 |
| `project_report.md` | 项目报告（含架构图、指标、失败案例） |
| `implementation_notes.md` | 实现说明 |

## 9. 反复制条款

以下情况判定未通过：

| 情况 | 说明 |
|------|------|
| 仅把教学脚本拼接运行 | 无迁移实现 |
| 报告没有失败案例分析 | 不满足要求 |
| 未接入 Agent 或 Workflow | 不满足要求 |
| 端到端评测样本 < 20 | 不满足要求 |

## 10. 验收标准（量化）

- [ ] 检索模块使用迁移实现
- [ ] Agent 或 Workflow 至少接入其一
- [ ] 检索评测样本 >= 50
- [ ] 端到端评测样本 >= 20
- [ ] 项目报告包含架构图、指标、失败案例
- [ ] 可演示命令可复现

## 11. 自检命令

完成本项目后，运行以下命令确认达成：

```bash
# 运行完整流程
python ingest.py --dir docs/
python build_index_transfer.py --input kb_docs/
python app_transfer.py --question "测试问题"
python eval_retrieval_transfer.py --dataset eval_set_transfer.json
python eval_project_transfer.py --output project_report.md

# 检查产物
cat project_report.md
cat implementation_notes.md
ls outputs/
```

预期结果：

- 所有脚本无报错执行
- 项目报告结构完整
- 评估指标可追踪
