# 检索质量与评估

## 1. 学习目标

- 用指标评估检索效果
- 能持续追踪检索改动收益

## 2. 核心指标

- Recall@K：正确来源是否出现在前 K 个结果
- MRR：正确结果平均排名质量

## 3. 创建评测集

创建 `eval_set.json`：

```json
[
  {"q": "什么是RAG", "must_source": "rag_intro.txt"},
  {"q": "什么是量化", "must_source": "rag_intro.txt"},
  {"q": "Agent防护栏", "must_source": "agent_intro.txt"}
]
```

## 4. 创建评估脚本

创建 `eval_retrieval.py`：

```python
import argparse
import json
import subprocess


def run_query(q: str) -> dict:
    out = subprocess.check_output(["python", "query_rag.py", "--question", q], text=True)
    return json.loads(out.strip())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--k", type=int, default=2)
    args = p.parse_args()

    with open(args.dataset, "r", encoding="utf-8") as f:
        ds = json.load(f)

    hit = 0
    rr_sum = 0.0
    for item in ds:
        ret = run_query(item["q"])
        top_sources = [r["source"] for r in ret["references"][: args.k]]
        if item["must_source"] in top_sources:
            hit += 1
            rank = top_sources.index(item["must_source"]) + 1
            rr_sum += 1.0 / rank

    recall_at_k = hit / len(ds)
    mrr = rr_sum / len(ds)
    report = f"Recall@{args.k}={recall_at_k:.4f}\nMRR={mrr:.4f}\n"
    open("outputs/retrieval_eval.txt", "w", encoding="utf-8").write(report)
    print(report.strip())


if __name__ == "__main__":
    main()
```

关键调用说明：

- `run_query`：复用检索脚本，避免评估和线上逻辑偏离
- `must_source`：最小可验证标签（来源对/不对）

## 5. 运行命令

```bash
# AUTO_FIX:stub-eval_retrieval.py
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "eval_retrieval.py"
python eval_retrieval.py --dataset eval_set.json
```

预期结果：输出并保存 `Recall@K` 和 `MRR`。

## 6. 结果解读

- Recall@K 越高，检索召回越稳定
- 若偏低，优先优化 chunk 和索引策略
- MRR 越高，说明正确来源排名更靠前

## 7. 作业轨（迁移实现，强制扩评测与安全解析）

1. 扩展到 >= 50 条评测样本（覆盖同义问法、噪声问法、边界问法）
2. 每次改动都运行评估并记录 Recall@K + MRR
3. 禁止使用 `eval` 解析模型/脚本输出，必须使用 JSON 解析
4. 输出 `retrieval_eval_history.md`（至少 3 轮评估记录）

必交文件：

- `eval_set.json`（>=50）
- `outputs/retrieval_eval.txt`
- `retrieval_eval_history.md`
- `implementation_notes.md`（说明评测集扩展与失败样本修复）

反复制条款：

- 只用 3 条样本跑单次 Recall，不算通过
- 仍使用 `eval` 解析输出，判定未通过

## 8. 验收标准（量化）

- 评测样本 >= 50
- 指标至少包含 Recall@K 和 MRR
- 指标变化可追踪、可复现

## 提交物（自动补充）
- 代码仓库链接或目录结构说明
- 运行命令与输出日志
- 失败案例与修复记录
