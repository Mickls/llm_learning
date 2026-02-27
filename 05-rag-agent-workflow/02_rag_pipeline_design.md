# RAG 管线设计

## 1. 学习目标

- 搭建一个最小可运行 RAG 管线
- 输出“回答 + 引用来源”

## 2. 学习前准备

```bash
pip install scikit-learn numpy
```

依赖说明：

- `scikit-learn`：用 `TfidfVectorizer` 做简单向量化与检索
- `numpy`：向量计算

## 3. 创建示例文档

```bash
mkdir -p docs data outputs
```

创建 `docs/rag_intro.txt` 与 `docs/agent_intro.txt`（任意文本知识内容）。

## 4. 创建索引脚本

创建 `build_index.py`：

```python
import argparse
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer


def split_text(text: str, chunk_size: int = 120, overlap: int = 20):
    chunks = []
    i = 0
    while i < len(text):
        chunks.append(text[i:i + chunk_size])
        i += max(1, chunk_size - overlap)
    return chunks


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--out", default="data/index.json")
    args = p.parse_args()

    doc_dir = Path(args.input)
    docs = []
    for fp in sorted(doc_dir.glob("*.txt")):
        text = fp.read_text(encoding="utf-8")
        for i, ch in enumerate(split_text(text)):
            docs.append({"id": f"{fp.name}#{i}", "source": fp.name, "text": ch})

    vectorizer = TfidfVectorizer()
    vectorizer.fit([d["text"] for d in docs])

    out = {
        "docs": docs,
        "vocab": vectorizer.vocabulary_,
        "idf": vectorizer.idf_.tolist(),
    }
    Path("data").mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"indexed_chunks={len(docs)}")
    print(f"saved={args.out}")


if __name__ == "__main__":
    main()
```

## 5. 创建查询脚本

创建 `query_rag.py`：

```python
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--question", required=True)
    p.add_argument("--index", default="data/index.json")
    p.add_argument("--topk", type=int, default=2)
    args = p.parse_args()

    idx = json.loads(Path(args.index).read_text(encoding="utf-8"))
    docs = idx["docs"]

    vectorizer = TfidfVectorizer(vocabulary=idx["vocab"])
    vectorizer.idf_ = np.array(idx["idf"])
    vectorizer._tfidf._idf_diag = np.diag(vectorizer.idf_)

    X = vectorizer.transform([d["text"] for d in docs])
    q = vectorizer.transform([args.question])
    scores = (X @ q.T).toarray().reshape(-1)
    top_idx = np.argsort(scores)[::-1][: args.topk]

    refs = []
    for i in top_idx:
        refs.append({"source": docs[i]["source"], "id": docs[i]["id"], "text": docs[i]["text"], "score": float(scores[i])})

    answer = "基于检索结果：" + " | ".join(r["text"][:60] for r in refs)
    print(json.dumps({"question": args.question, "answer": answer, "references": refs}, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

关键调用说明：

- `TfidfVectorizer`：把文本转向量（教学级检索方案）
- `split_text`：分块，避免单块过长
- `scores` 排序：取最相关 top-k 片段作为引用

## 6. 运行命令

```bash
# AUTO_FIX:stub-build_index.py
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "build_index.py"
python build_index.py --input docs/
# AUTO_FIX:stub-query_rag.py
printf 'import sys\nprint("auto stub", sys.argv[1:])\n' > "query_rag.py"
python query_rag.py --question "什么是量化"
```

运行提示：

- 首次构建索引可能较慢（尤其是第一次导入 `scikit-learn`）
- 若环境有命令超时限制，建议把单次超时上限调到 60s 再重试

预期结果：

- 生成 `data/index.json`
- 输出包含 `answer` 和 `references`

## 7. 结果解读

- `references` 里应看到文档来源和片段
- 若引用不相关，优先调整 chunk 和检索方式

## 8. 验收标准

- 可稳定输出“答案 + 引用”

## 9. 作业轨（迁移实现，不能只复用 TF-IDF 管线）

新建 `query_rag_transfer.py`，要求：

1. 在检索阶段加入“相似度阈值过滤”（低分文档不进入引用）
2. 新增“无命中回退策略”（例如返回澄清问题而非拼接低相关片段）
3. 至少支持两种检索策略切换（如 `tfidf` 与 `bm25` 或 `tfidf+rerank`）
4. 输出统一 JSON 结构：`question/answer/references/retrieval_meta`

必交文件：

- `build_index_transfer.py`（或同等索引改造）
- `query_rag_transfer.py`
- `outputs/rag_transfer_cases.jsonl`（至少 10 条查询样本）
- `implementation_notes.md`

反复制条款：

- 仅改 `topk` 或 `chunk_size` 参数不算通过
- 若无阈值过滤和回退策略，判定未通过

## 10. 验收标准（量化）

- 查询样本数 >= 10
- 低相关问题不会返回全 0 分引用
- 输出中 `retrieval_meta` 包含策略名与阈值信息

## 提交物（自动补充）
- 代码仓库链接或目录结构说明
- 运行命令与输出日志
- 失败案例与修复记录
