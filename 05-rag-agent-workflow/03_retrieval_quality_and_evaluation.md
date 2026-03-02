# 检索质量与评估

## 1. 学习目标

完成本节后，你应该能独立完成这些事：

- 理解 Recall@K 和 MRR 指标的含义与计算方法
- 设计评测集并批量评估检索效果
- 追踪检索改动收益，形成可复现的评估报告
- 避免使用 `eval()` 解析输出，采用安全的 JSON 解析

## 2. 为什么需要评估检索质量

没有量化评估，就无法知道改动是否有效：

| 场景 | 问题 | 解决方案 |
|------|------|---------|
| 换了分块策略 | 不知道效果如何 | 评估对比 |
| 增加了文档 | 不知道召回是否下降 | 持续监控 |
| 用户反馈答案不准 | 不知道是检索还是生成问题 | 定位指标 |

## 3. 核心指标详解

### 3.1 Recall@K

**定义**：正确来源是否出现在前 K 个结果中。

```
Recall@K = (命中的查询数) / (总查询数)
```

**示例**：

| 查询 | 正确来源 | 检索结果 Top-2 | 是否命中 |
|------|---------|---------------|---------|
| "什么是RAG" | rag_intro.txt | [rag_intro.txt, agent_intro.txt] | 是 |
| "Agent防护" | agent_intro.txt | [rag_intro.txt, other.txt] | 否 |

Recall@2 = 1/2 = 0.5

### 3.2 MRR (Mean Reciprocal Rank)

**定义**：正确结果的平均排名倒数。

```
MRR = avg(1 / 正确结果排名)
```

**示例**：

| 查询 | 正确来源 | 检索结果排名 | RR |
|------|---------|-------------|-----|
| "什么是RAG" | rag_intro.txt | 第 1 位 | 1.0 |
| "Agent防护" | agent_intro.txt | 第 3 位 | 0.33 |
| "量化方法" | quant.txt | 未出现 | 0 |

MRR = (1.0 + 0.33 + 0) / 3 = 0.44

### 3.3 指标对比

| 指标 | 关注点 | 适用场景 |
|------|-------|---------|
| Recall@K | 召回率 | 只要出现即可 |
| MRR | 排名质量 | 排名越前越好 |

## 4. 依赖说明

本小节需要安装以下依赖：

```bash
pip install scikit-learn numpy
```

| 包名 | 用途 | 版本要求 |
|------|------|---------|
| `scikit-learn` | TF-IDF 向量化 | >= 1.0 |
| `numpy` | 向量计算 | >= 1.20 |

## 5. 创建评测集

创建 `eval_set.json`：

```json
[
  {"id": "q1", "q": "什么是RAG", "must_source": "rag_intro.txt"},
  {"id": "q2", "q": "RAG的应用场景", "must_source": "rag_intro.txt"},
  {"id": "q3", "q": "什么是Agent", "must_source": "agent_intro.txt"},
  {"id": "q4", "q": "Agent防护栏", "must_source": "agent_intro.txt"},
  {"id": "q5", "q": "检索增强生成", "must_source": "rag_intro.txt"},
  {"id": "q6", "q": "智能体的定义", "must_source": "agent_intro.txt"},
  {"id": "q7", "q": "RAG和微调的区别", "must_source": "rag_intro.txt"},
  {"id": "q8", "q": "Agent工具调用", "must_source": "agent_intro.txt"}
]
```

### 评测集设计要求

| 类型 | 说明 | 示例 |
|------|------|------|
| 精确匹配 | 直接使用文档关键词 | "什么是RAG" |
| 同义问法 | 换一种说法 | "检索增强生成" |
| 边界问法 | 跨文档查询 | "RAG和Agent的区别" |

## 6. 创建评估脚本

创建 `eval_retrieval.py`：

```python
import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class EvalResult:
    """单条评估结果"""
    query_id: str
    query: str
    must_source: str
    hit: bool
    rank: Optional[int]
    retrieved_sources: list[str]
    scores: list[float]


@dataclass
class MetricResult:
    """指标结果"""
    recall_at_k: float
    mrr: float
    total_queries: int
    hit_count: int


def run_query(question: str, index_path: str = "data/index.json", topk: int = 5) -> dict:
    """
    调用查询脚本并返回结果

    注意：使用 subprocess + JSON 解析，避免使用 eval()
    """
    try:
        cmd = [
            sys.executable, "query_rag.py",
            "--question", question,
            "--index", index_path,
            "--topk", str(topk)
        ]
        out = subprocess.check_output(cmd, text=True, timeout=30)
        # 安全解析：使用 json.loads 而非 eval
        return json.loads(out.strip())
    except subprocess.TimeoutExpired:
        print(f"Warning: Query timeout for '{question}'")
        return {"question": question, "answer": "", "references": []}
    except json.JSONDecodeError as e:
        print(f"Warning: JSON decode error for '{question}': {e}")
        return {"question": question, "answer": "", "references": []}
    except Exception as e:
        print(f"Warning: Query failed for '{question}': {e}")
        return {"question": question, "answer": "", "references": []}


def evaluate_single(
    query_id: str,
    query: str,
    must_source: str,
    retrieved_sources: list[str],
    k: int = 2
) -> EvalResult:
    """
    评估单条查询

    Args:
        query_id: 查询 ID
        query: 查询文本
        must_source: 期望的正确来源
        retrieved_sources: 检索结果来源列表
        k: Recall@K 的 K 值

    Returns:
        EvalResult: 评估结果
    """
    top_k_sources = retrieved_sources[:k]

    if must_source in top_k_sources:
        hit = True
        rank = top_k_sources.index(must_source) + 1
    else:
        hit = False
        rank = None

    return EvalResult(
        query_id=query_id,
        query=query,
        must_source=must_source,
        hit=hit,
        rank=rank,
        retrieved_sources=retrieved_sources,
        scores=[]
    )


def compute_metrics(results: list[EvalResult], k: int) -> MetricResult:
    """
    计算 Recall@K 和 MRR

    Args:
        results: 评估结果列表
        k: Recall@K 的 K 值

    Returns:
        MetricResult: 指标结果
    """
    if not results:
        return MetricResult(0.0, 0.0, 0, 0)

    hit_count = sum(1 for r in results if r.hit)
    recall_at_k = hit_count / len(results)

    # MRR: 只计算命中的查询
    rr_sum = 0.0
    for r in results:
        if r.hit and r.rank:
            rr_sum += 1.0 / r.rank
    mrr = rr_sum / len(results)  # 注意：除以总数，不是命中数

    return MetricResult(
        recall_at_k=recall_at_k,
        mrr=mrr,
        total_queries=len(results),
        hit_count=hit_count
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate retrieval quality")
    p.add_argument("--dataset", required=True, help="Path to evaluation dataset JSON")
    p.add_argument("--index", default="data/index.json", help="Path to index file")
    p.add_argument("--k", type=int, default=2, help="K value for Recall@K")
    p.add_argument("--topk", type=int, default=5, help="Number of results to retrieve")
    p.add_argument("--output", default="outputs/retrieval_eval.txt", help="Output file")
    args = p.parse_args()

    # 加载评测集
    with open(args.dataset, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"=== Retrieval Evaluation ===")
    print(f"Dataset: {args.dataset}")
    print(f"Queries: {len(dataset)}")
    print(f"K: {args.k}")
    print()

    # 执行评估
    results = []
    for item in dataset:
        query_result = run_query(item["q"], args.index, args.topk)
        retrieved_sources = [r["source"] for r in query_result.get("references", [])]

        eval_result = evaluate_single(
            query_id=item.get("id", item["q"]),
            query=item["q"],
            must_source=item["must_source"],
            retrieved_sources=retrieved_sources,
            k=args.k
        )
        results.append(eval_result)

        # 打印进度
        status = "HIT" if eval_result.hit else "MISS"
        print(f"  [{status}] {item['q'][:30]}... -> {item['must_source']}")

    # 计算指标
    metrics = compute_metrics(results, args.k)

    # 输出结果
    print()
    print(f"=== Results ===")
    print(f"Recall@{args.k}: {metrics.recall_at_k:.4f}")
    print(f"MRR: {metrics.mrr:.4f}")
    print(f"Hit count: {metrics.hit_count}/{metrics.total_queries}")

    # 保存报告
    Path("outputs").mkdir(exist_ok=True)

    # 文本报告
    report_lines = [
        f"# Retrieval Evaluation Report",
        f"",
        f"## Metrics",
        f"",
        f"- Recall@{args.k}: {metrics.recall_at_k:.4f}",
        f"- MRR: {metrics.mrr:.4f}",
        f"- Total queries: {metrics.total_queries}",
        f"- Hit count: {metrics.hit_count}",
        f"",
        f"## Per-Query Results",
        f"",
        f"| ID | Query | Must Source | Status | Rank |",
        f"|----|-------|-------------|--------|------|",
    ]
    for r in results:
        status = "HIT" if r.hit else "MISS"
        rank = str(r.rank) if r.rank else "-"
        report_lines.append(f"| {r.query_id} | {r.query[:20]}... | {r.must_source} | {status} | {rank} |")

    report_lines.extend([
        f"",
        f"## Missed Queries",
        f"",
    ])
    for r in results:
        if not r.hit:
            report_lines.append(f"- {r.query_id}: {r.query}")
            report_lines.append(f"  - Expected: {r.must_source}")
            report_lines.append(f"  - Got: {r.retrieved_sources[:3]}")

    report_text = "\n".join(report_lines)
    Path(args.output).write_text(report_text, encoding="utf-8")
    print(f"\nSaved to: {args.output}")

    # JSON 报告（便于后续分析）
    json_output = args.output.replace(".txt", ".json")
    json_data = {
        "metrics": {
            "recall_at_k": metrics.recall_at_k,
            "mrr": metrics.mrr,
            "k": args.k,
            "total_queries": metrics.total_queries,
            "hit_count": metrics.hit_count,
        },
        "results": [
            {
                "query_id": r.query_id,
                "query": r.query,
                "must_source": r.must_source,
                "hit": r.hit,
                "rank": r.rank,
                "retrieved_sources": r.retrieved_sources,
            }
            for r in results
        ]
    }
    Path(json_output).write_text(json.dumps(json_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON saved to: {json_output}")


if __name__ == "__main__":
    main()
```

## 7. 运行命令

```bash
# 步骤 1：确保已构建索引
python build_index.py --input docs/

# 步骤 2：运行评估
python eval_retrieval.py --dataset eval_set.json --k 2

# 步骤 3：查看报告
cat outputs/retrieval_eval.txt
```

### 命令说明

| 命令 | 作用 |
|------|------|
| `python eval_retrieval.py --dataset eval_set.json` | 运行评估 |
| `--k 2` | 计算 Recall@2 |
| `--topk 5` | 检索 top-5 结果 |
| `--output outputs/result.txt` | 指定输出文件 |

### 预期结果

```
=== Retrieval Evaluation ===
Dataset: eval_set.json
Queries: 8
K: 2

  [HIT] 什么是RAG... -> rag_intro.txt
  [HIT] RAG的应用场景... -> rag_intro.txt
  [MISS] 什么是Agent... -> agent_intro.txt
  ...

=== Results ===
Recall@2: 0.7500
MRR: 0.6250
Hit count: 6/8

Saved to: outputs/retrieval_eval.txt
```

## 8. 关键调用说明

| 函数/类 | 作用 |
|---------|------|
| `EvalResult` | 单条评估结果结构 |
| `MetricResult` | 指标结果结构 |
| `run_query()` | 调用查询脚本（使用 JSON 解析） |
| `evaluate_single()` | 评估单条查询 |
| `compute_metrics()` | 计算 Recall@K 和 MRR |

## 9. 结果解读

| 指标 | 范围 | 好坏判断 |
|------|------|---------|
| Recall@K | 0-1 | 越高越好，>= 0.8 为优秀 |
| MRR | 0-1 | 越高越好，>= 0.7 为优秀 |

### 优化方向

| 指标低 | 可能原因 | 优化方向 |
|--------|---------|---------|
| Recall@K 低 | 召回不足 | 增大 K、改进分块、优化检索策略 |
| MRR 低 | 排名不准 | 改进相似度计算、加入 rerank |

## 10. 作业轨（迁移实现）

新建 `eval_retrieval_transfer.py`，必须满足以下要求：

### 10.1 必须完成项

| 要求 | 说明 | 验收标准 |
|------|------|---------|
| 评测样本 >= 50 | 覆盖同义问法、噪声问法、边界问法 | JSON 文件有 50+ 条 |
| 多轮评估 | 至少 3 轮评估记录 | 有 history 文件 |
| JSON 解析 | 禁止 `eval()` | 代码审查 |
| 追踪报告 | 记录每次改动的指标变化 | 有对比分析 |

### 10.2 迁移约束

```python
# 示例：迁移版评测集结构
{
  "version": "1.0",
  "created_at": "2026-03-02",
  "queries": [
    {
      "id": "q1",
      "q": "什么是RAG",
      "must_source": "rag_intro.txt",
      "category": "exact_match",    # 新增：查询类型
      "difficulty": "easy"           # 新增：难度
    }
  ]
}

# 示例：评估历史记录结构
{
  "runs": [
    {
      "timestamp": "2026-03-02T10:00:00",
      "config": {"chunk_size": 120, "strategy": "tfidf"},
      "metrics": {"recall_at_2": 0.75, "mrr": 0.62}
    }
  ]
}
```

### 10.3 建议命令

```bash
python eval_retrieval_transfer.py \
    --dataset eval_set_transfer.json \
    --k 2 \
    --history retrieval_eval_history.json
```

### 10.4 必交文件

| 文件 | 说明 |
|------|------|
| `eval_retrieval_transfer.py` | 迁移版评估脚本 |
| `eval_set_transfer.json` | 包含 >= 50 条样本 |
| `outputs/retrieval_eval.txt` | 最新评估报告 |
| `retrieval_eval_history.md` | 至少 3 轮评估记录与对比 |
| `implementation_notes.md` | 说明评测集扩展与失败样本修复 |

## 11. 反复制条款

以下情况判定未通过：

| 情况 | 说明 |
|------|------|
| 样本数 < 50 | 不满足评测要求 |
| 使用 `eval()` 解析 | 安全风险 |
| 只有单轮评估 | 无法追踪改动收益 |
| 无误判分析 | 缺少迭代改进 |

## 12. 验收标准（量化）

- [ ] 评测样本 >= 50
- [ ] 同时报告 Recall@K 和 MRR
- [ ] 评估历史 >= 3 轮
- [ ] 使用 JSON 解析，禁止 `eval()`
- [ ] 指标变化可追踪、可复现

## 13. 自检命令

完成本节后，运行以下命令确认达成：

```bash
# 运行评估
python eval_retrieval_transfer.py --dataset eval_set_transfer.json

# 检查输出
cat outputs/retrieval_eval.txt
cat retrieval_eval_history.md
cat implementation_notes.md

# 检查样本数
python -c "import json; d=json.load(open('eval_set_transfer.json')); print(f'Samples: {len(d)}')"
```

预期结果：

- 脚本无报错执行
- 样本数 >= 50
- 输出包含 Recall@K 和 MRR
- 历史记录 >= 3 轮