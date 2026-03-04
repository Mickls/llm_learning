# RAG 管线设计

## 1. 学习目标

完成本节后，你应该能独立完成这些事：

- 搭建一个最小可运行的 RAG 管线
- 实现文档切分、向量化、检索、回答生成的完整流程
- 输出"回答 + 引用来源"的可追溯结果
- 理解 TF-IDF 向量化原理及其局限性

## 2. 为什么需要 RAG 管线

直接把知识塞进 Prompt 有几个问题：

| 问题 | 说明 | RAG 解决方案 |
|------|------|-------------|
| 知识量太大 | 超出上下文窗口限制 | 检索只取相关片段 |
| 知识会过时 | 每次更新都要重新训练 | 知识库可独立更新 |
| 无法追溯来源 | 用户不知道答案从哪来 | 返回引用来源 |

## 3. 依赖说明

本小节需要安装以下依赖：

```bash
pip install scikit-learn numpy
```

| 包名 | 用途 | 版本要求 |
|------|------|---------|
| `scikit-learn` | TF-IDF 向量化 | >= 1.0 |
| `numpy` | 向量计算 | >= 1.20 |

## 4. 创建示例文档

```bash
mkdir -p docs data outputs
```

创建 `docs/rag_intro.txt`：

```
RAG（Retrieval-Augmented Generation）是一种结合检索和生成的技术方案。
它通过检索相关文档片段来增强大模型的上下文，从而生成更准确的回答。
RAG 适用于知识更新频繁、需要可追溯引用的场景。
```

创建 `docs/agent_intro.txt`：

```
Agent 是能够自主规划和执行任务的智能体。
它通过工具调用和上下文记忆来完成复杂任务。
Agent 需要设置防护栏来避免危险操作。
```

## 5. 创建索引脚本

创建 `build_index.py`：

```python
import argparse
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer


def split_text(text: str, chunk_size: int = 120, overlap: int = 20) -> list[str]:
    """
    将文本切分为重叠片段

    Args:
        text: 原始文本
        chunk_size: 片段大小（字符数）
        overlap: 片段重叠大小

    Returns:
        文本片段列表
    """
    chunks = []
    i = 0
    while i < len(text):
        chunks.append(text[i:i + chunk_size])
        i += max(1, chunk_size - overlap)
    return chunks


def main() -> None:
    p = argparse.ArgumentParser(description="Build TF-IDF index from documents")
    p.add_argument("--input", required=True, help="Input directory with .txt files")
    p.add_argument("--out", default="data/index.json", help="Output index file")
    p.add_argument("--chunk-size", type=int, default=120, help="Chunk size in characters")
    p.add_argument("--overlap", type=int, default=20, help="Chunk overlap in characters")
    args = p.parse_args()

    # 读取文档并切分
    doc_dir = Path(args.input)
    docs = []
    for fp in sorted(doc_dir.glob("*.txt")):
        text = fp.read_text(encoding="utf-8")
        for i, ch in enumerate(split_text(text, args.chunk_size, args.overlap)):
            docs.append({
                "id": f"{fp.stem}#{i}",
                "source": fp.name,
                "text": ch
            })

    if not docs:
        print("Warning: No documents found")
        return

    # 构建 TF-IDF 向量化器
    vectorizer = TfidfVectorizer()
    vectorizer.fit([d["text"] for d in docs])

    # 保存索引
    out = {
        "docs": docs,
        "vocab": vectorizer.vocabulary_,
        "idf": vectorizer.idf_.tolist(),
        "config": {
            "chunk_size": args.chunk_size,
            "overlap": args.overlap,
        }
    }
    Path("data").mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== Index Build Complete ===")
    print(f"Documents: {len(list(doc_dir.glob('*.txt')))}")
    print(f"Chunks: {len(docs)}")
    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"Saved to: {args.out}")


if __name__ == "__main__":
    main()
```

## 6. 创建查询脚本

创建 `query_rag.py`：

```python
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def load_index(index_path: str) -> dict:
    """加载索引文件"""
    return json.loads(Path(index_path).read_text(encoding="utf-8"))


def create_vectorizer_from_index(index: dict):
    """从索引重建向量化器"""
    vectorizer = TfidfVectorizer(vocabulary=index["vocab"])
    vectorizer.idf_ = np.array(index["idf"])
    vectorizer._tfidf._idf_diag = np.diag(vectorizer.idf_)
    return vectorizer


def search(query: str, index: dict, vectorizer, topk: int = 2) -> list[dict]:
    """
    执行检索

    Args:
        query: 查询文本
        index: 索引数据
        vectorizer: TF-IDF 向量化器
        topk: 返回结果数量

    Returns:
        检索结果列表，包含 source, id, text, score
    """
    docs = index["docs"]

    # 向量化文档和查询
    X = vectorizer.transform([d["text"] for d in docs])
    q = vectorizer.transform([query])

    # 计算相似度
    scores = (X @ q.T).toarray().reshape(-1)
    top_idx = np.argsort(scores)[::-1][:topk]

    # 构建结果
    results = []
    for i in top_idx:
        results.append({
            "source": docs[i]["source"],
            "id": docs[i]["id"],
            "text": docs[i]["text"],
            "score": float(scores[i])
        })

    return results


def generate_answer(query: str, references: list[dict]) -> str:
    """
    基于检索结果生成回答

    Args:
        query: 用户问题
        references: 检索结果

    Returns:
        生成的回答
    """
    if not references:
        return "抱歉，未找到相关信息。"

    # 教学版：简单拼接相关片段
    context_parts = [r["text"][:60] for r in references if r["score"] > 0]
    if not context_parts:
        return "抱歉，未找到高相关度的信息。"

    answer = "基于检索结果：" + " | ".join(context_parts)
    return answer


def main() -> None:
    p = argparse.ArgumentParser(description="Query RAG system")
    p.add_argument("--question", required=True, help="Question to ask")
    p.add_argument("--index", default="data/index.json", help="Index file path")
    p.add_argument("--topk", type=int, default=2, help="Number of results to return")
    p.add_argument("--output", help="Output file path (optional)")
    args = p.parse_args()

    # 加载索引
    index = load_index(args.index)
    vectorizer = create_vectorizer_from_index(index)

    # 检索
    references = search(args.question, index, vectorizer, args.topk)

    # 生成回答
    answer = generate_answer(args.question, references)

    # 输出结果
    result = {
        "question": args.question,
        "answer": answer,
        "references": references,
        "meta": {
            "topk": args.topk,
            "chunks_total": len(index["docs"]),
        }
    }

    output_json = json.dumps(result, ensure_ascii=False, indent=2)
    print(output_json)

    # 可选：保存到文件
    if args.output:
        Path(args.output).write_text(output_json, encoding="utf-8")
        print(f"\nSaved to: {args.output}")


if __name__ == "__main__":
    main()
```

## 7. 运行命令

```bash
# 步骤 1：构建索引
python build_index.py --input docs/

# 步骤 2：执行查询
python query_rag.py --question "什么是RAG"
python query_rag.py --question "Agent有什么用" --topk 3

# 步骤 3：保存结果
python query_rag.py --question "什么是量化" --output outputs/query_result.json
```

### 命令说明

| 命令 | 作用 |
|------|------|
| `python build_index.py --input docs/` | 从 docs/ 目录构建索引 |
| `--out data/index.json` | 指定索引输出路径 |
| `--chunk-size 120` | 设置片段大小 |
| `--overlap 20` | 设置片段重叠 |
| `python query_rag.py --question "xxx"` | 执行查询 |
| `--topk 3` | 返回 top-3 结果 |
| `--output outputs/result.json` | 保存结果到文件 |

### 预期结果

```json
{
  "question": "什么是RAG",
  "answer": "基于检索结果：RAG（Retrieval-Augmented Generation）是一种结合检索和生成的技术方案。",
  "references": [
    {
      "source": "rag_intro.txt",
      "id": "rag_intro#0",
      "text": "RAG（Retrieval-Augmented Generation）是一种结合检索和生成的技术方案。",
      "score": 0.85
    }
  ],
  "meta": {
    "topk": 2,
    "chunks_total": 6
  }
}
```

## 8. 关键调用说明

| 函数/类 | 作用 |
|---------|------|
| `TfidfVectorizer` | 把文本转向量（教学级检索方案） |
| `split_text()` | 分块，避免单块过长 |
| `load_index()` | 加载索引文件 |
| `search()` | 计算相似度并返回 top-k |
| `generate_answer()` | 基于检索结果生成回答 |

## 9. 结果解读

| 输出字段 | 含义 |
|---------|------|
| `question` | 用户问题 |
| `answer` | 生成的回答 |
| `references` | 引用来源列表 |
| `references[].source` | 来源文件名 |
| `references[].id` | 片段 ID |
| `references[].text` | 片段内容 |
| `references[].score` | 相似度分数 |
| `meta.topk` | 返回结果数 |
| `meta.chunks_total` | 索引片段总数 |

### 常见问题

| 问题 | 原因 | 解决方案 |
|------|------|---------|
| 引用不相关 | 分块策略不当 | 调整 chunk_size/overlap |
| 相似度全是 0 | 词汇不匹配 | 检查分词或换用其他向量化 |
| 未找到结果 | 索引为空或查询为空 | 检查索引构建 |

## 10. 作业轨（迁移实现）

新建 `query_rag_transfer.py`，必须满足以下要求：

### 10.1 必须完成项

| 要求 | 说明 | 验收标准 |
|------|------|---------|
| 相似度阈值过滤 | 低分文档不进入引用 | 有阈值参数 |
| 无命中回退策略 | 返回澄清问题而非拼接低相关片段 | 有回退逻辑 |
| 多检索策略 | 支持至少两种策略切换 | `tfidf` 和 `bm25` 或 `tfidf+rerank` |
| 统一 JSON 输出 | `question/answer/references/retrieval_meta` | 结构完整 |

### 10.2 迁移约束

```python
# 示例：迁移版必须新增的功能
@dataclass
class RetrievalConfig:
    """检索配置"""
    strategy: str = "tfidf"        # tfidf / bm25 / hybrid
    threshold: float = 0.1         # 相似度阈值
    no_hit_action: str = "clarify" # clarify / empty / fallback

def search_with_threshold(query, index, config) -> list[dict]:
    """带阈值过滤的检索"""
    raw_hits = index.search(query=query, strategy=config.strategy)
    return [h for h in raw_hits if h.get("score", 0.0) >= config.threshold]

def handle_no_hit(query) -> str:
    """无命中时的回退处理"""
    return (
        f"未检索到足够相关的知识片段。"
        f"请补充上下文后重试：{query}"
    )
```

### 10.3 建议命令

```bash
python build_index_transfer.py --input docs/ --strategy bm25
python query_rag_transfer.py \
    --question "测试问题" \
    --strategy tfidf \
    --threshold 0.1 \
    --no-hit clarify
```

### 10.4 必交文件

| 文件 | 说明 |
|------|------|
| `build_index_transfer.py` | 迁移版索引脚本 |
| `query_rag_transfer.py` | 迁移版查询脚本 |
| `outputs/rag_transfer_cases.jsonl` | 至少 10 条查询样本 |
| `implementation_notes.md` | 说明与教学脚本结构差异 |

## 11. 反复制条款

以下情况判定未通过：

| 情况 | 说明 |
|------|------|
| 仅改 topk 或 chunk_size | 无结构性改动 |
| 无阈值过滤 | 缺少核心功能 |
| 无回退策略 | 缺少核心功能 |
| 输出无 retrieval_meta | 结构不完整 |

## 12. 验收标准（量化）

- [ ] 查询样本数 >= 10
- [ ] 低相关问题不会返回全 0 分引用
- [ ] 输出中 `retrieval_meta` 包含策略名与阈值信息
- [ ] 至少支持两种检索策略

## 13. 自检命令

完成本节后，运行以下命令确认达成：

```bash
# 构建索引
python build_index_transfer.py --input docs/

# 执行测试查询
python query_rag_transfer.py --question "测试问题" --threshold 0.1

# 检查输出
cat outputs/rag_transfer_cases.jsonl
cat implementation_notes.md
```

预期结果：

- 脚本无报错执行
- 输出包含完整 JSON 结构
- 低相关问题有回退处理
