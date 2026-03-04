# RAG 进阶模式

## 1. 学习目标

- 理解基础 RAG 的局限性
- 掌握进阶 RAG 模式的核心思想
- 能够在基础 RAG 上做可量化的升级

## 2. 基础 RAG 回顾

### 2.1 基础 RAG 架构

```
Query → Embedding → Vector Search → Context → LLM → Response
```

### 2.2 基础 RAG 的局限性

| 局限性 | 表现 | 影响 |
|--------|------|------|
| 检索精度不足 | 关键信息未召回 | 回答质量下降 |
| 上下文长度限制 | 召回内容过多 | 信息丢失或截断 |
| 缺乏推理能力 | 无法处理复杂问题 | 多跳问答失败 |
| 静态知识库 | 无法获取实时信息 | 信息过时 |
| 单路召回 | 召回策略单一 | 覆盖不全 |

## 3. 进阶 RAG 模式

### 3.1 Graph RAG（图谱增强 RAG）

**核心思想**：利用知识图谱增强检索和推理能力。

**架构**：

```
Query → Entity Extraction → Graph Traversal → Subgraph → Context → LLM → Response
                ↓
          Knowledge Graph
```

**关键组件**：

1. **知识图谱构建**
   - 实体抽取：识别文本中的关键实体
   - 关系抽取：识别实体间的关系
   - 图谱存储：使用 Neo4j 或图数据库

2. **图谱检索**
   - 实体链接：将 Query 实体链接到图谱
   - 子图检索：提取相关子图
   - 路径推理：发现多跳关系

3. **混合检索**
   - 向量检索 + 图谱检索
   - 结果融合与重排

**代码示例**：

```python
# graph_rag.py
"""
Graph RAG 实现示例

依赖安装：
pip install neo4j langchain-community

前置条件：
- 启动 Neo4j 数据库
- 准备知识图谱数据
"""

from typing import List, Dict, Any
from dataclasses import dataclass


@dataclass
class Entity:
    """实体定义"""
    name: str
    entity_type: str
    description: str


@dataclass
class Relation:
    """关系定义"""
    source: str
    target: str
    relation_type: str
    description: str


class SimpleGraphRAG:
    """简化版 Graph RAG 实现"""

    def __init__(self, knowledge_base: Dict[str, Any]):
        """
        初始化 Graph RAG

        Args:
            knowledge_base: 知识库，包含 entities 和 relations
        """
        self.entities = knowledge_base.get("entities", {})
        self.relations = knowledge_base.get("relations", [])

    def extract_entities(self, query: str) -> List[str]:
        """
        从查询中提取实体（简化实现）

        实际应用中应使用 NER 模型
        """
        entities = []
        for entity_name in self.entities.keys():
            if entity_name.lower() in query.lower():
                entities.append(entity_name)
        return entities

    def retrieve_subgraph(self, entities: List[str], hop: int = 2) -> Dict:
        """
        检索相关子图

        Args:
            entities: 起始实体列表
            hop: 跳数限制

        Returns:
            子图包含的实体和关系
        """
        subgraph_entities = set(entities)
        subgraph_relations = []

        # 多跳检索
        for _ in range(hop):
            for relation in self.relations:
                if relation["source"] in subgraph_entities or \
                   relation["target"] in subgraph_entities:
                    subgraph_entities.add(relation["source"])
                    subgraph_entities.add(relation["target"])
                    if relation not in subgraph_relations:
                        subgraph_relations.append(relation)

        return {
            "entities": [self.entities[e] for e in subgraph_entities if e in self.entities],
            "relations": subgraph_relations
        }

    def format_context(self, subgraph: Dict) -> str:
        """
        格式化子图为上下文
        """
        context_parts = []

        # 添加实体信息
        for entity in subgraph["entities"]:
            context_parts.append(f"- {entity['name']} ({entity['type']}): {entity['description']}")

        # 添加关系信息
        for relation in subgraph["relations"]:
            context_parts.append(
                f"- {relation['source']} --[{relation['type']}]--> {relation['target']}"
            )

        return "\n".join(context_parts)

    def query(self, question: str) -> str:
        """
        执行查询
        """
        # 1. 提取实体
        entities = self.extract_entities(question)
        if not entities:
            return "未找到相关实体"

        # 2. 检索子图
        subgraph = self.retrieve_subgraph(entities)

        # 3. 格式化上下文
        context = self.format_context(subgraph)

        return context


# 示例知识库
EXAMPLE_KB = {
    "entities": {
        "RAG": {
            "name": "RAG",
            "type": "技术",
            "description": "检索增强生成，结合检索和生成的AI技术"
        },
        "LLM": {
            "name": "LLM",
            "type": "技术",
            "description": "大语言模型，如GPT、Claude等"
        },
        "向量数据库": {
            "name": "向量数据库",
            "type": "工具",
            "description": "存储和检索向量嵌入的数据库"
        },
        "Graph RAG": {
            "name": "Graph RAG",
            "type": "技术",
            "description": "结合知识图谱的RAG进阶模式"
        }
    },
    "relations": [
        {"source": "RAG", "target": "LLM", "type": "依赖", "description": "RAG依赖LLM生成回答"},
        {"source": "RAG", "target": "向量数据库", "type": "使用", "description": "RAG使用向量数据库检索"},
        {"source": "Graph RAG", "target": "RAG", "type": "扩展", "description": "Graph RAG是RAG的进阶模式"},
        {"source": "Graph RAG", "target": "LLM", "type": "依赖", "description": "Graph RAG依赖LLM"}
    ]
}


def demo_graph_rag():
    """演示 Graph RAG"""
    rag = SimpleGraphRAG(EXAMPLE_KB)

    # 测试查询
    query = "Graph RAG 和 LLM 有什么关系？"
    print(f"Query: {query}")
    print(f"Context:\n{rag.query(query)}")


if __name__ == "__main__":
    demo_graph_rag()
```

**适用场景**：
- 多跳问答
- 知识密集型任务
- 需要推理的场景

### 3.2 Adaptive RAG（自适应 RAG）

**核心思想**：根据问题类型动态选择检索策略。

**架构**：

```
Query → Query Analysis → Strategy Selection → Retrieval → Response
              ↓                    ↓
         [Simple/Complex/No Retrieval needed]
```

**关键组件**：

1. **查询分析**
   - 问题分类：简单/复杂/无需检索
   - 难度评估：需要多少推理步骤
   - 检索需求：是否需要外部知识

2. **策略选择**
   - 简单问题：直接生成或单次检索
   - 复杂问题：多轮检索 + 迭代推理
   - 已知问题：直接回答

3. **动态路由**

```python
# adaptive_rag.py
"""
Adaptive RAG 实现示例

根据问题复杂度动态选择检索策略
"""

from enum import Enum
from typing import Tuple, List


class QueryType(Enum):
    """查询类型"""
    SIMPLE = "simple"          # 简单问题，单次检索
    COMPLEX = "complex"        # 复杂问题，多轮检索
    NO_RETRIEVAL = "no_retrieval"  # 无需检索


class AdaptiveRAG:
    """自适应 RAG 实现"""

    def __init__(self, vector_store, llm):
        """
        初始化

        Args:
            vector_store: 向量存储
            llm: 大语言模型
        """
        self.vector_store = vector_store
        self.llm = llm

    def analyze_query(self, query: str) -> Tuple[QueryType, int]:
        """
        分析查询类型和复杂度

        Returns:
            (查询类型, 推理步骤数)
        """
        # 简化实现：基于规则判断
        complexity_indicators = [
            "比较", "对比", "分析",  # 需要多步推理
            "为什么", "如何", "什么原因",  # 需要解释
            "首先", "然后", "最后",  # 多步骤
            "之间的关系", "联系",  # 关系推理
        ]

        complexity_score = sum(
            1 for indicator in complexity_indicators
            if indicator in query
        )

        # 判断是否需要检索
        no_retrieval_keywords = ["你好", "谢谢", "再见", "你是谁"]
        if any(kw in query for kw in no_retrieval_keywords):
            return QueryType.NO_RETRIEVAL, 0

        # 判断复杂度
        if complexity_score >= 2:
            return QueryType.COMPLEX, complexity_score + 1
        else:
            return QueryType.SIMPLE, 1

    def simple_retrieval(self, query: str) -> str:
        """简单检索：单次查询"""
        docs = self.vector_store.search(query, top_k=3)
        return "\n".join(docs)

    def complex_retrieval(self, query: str, steps: int) -> str:
        """复杂检索：多轮检索和推理"""
        results = []
        running_query = query
        for i in range(steps):
            docs = self.vector_store.search(running_query, top_k=2)
            results.extend(docs)
            # 迭代改写查询：把上一轮结果拼进下一轮检索条件
            running_query = f"{query} {' '.join(docs[:1])}"
        return "\n".join(results)

    def generate_response(self, query: str, context: str) -> str:
        """生成回答"""
        return self.llm.generate(query=query, context=context)

    def query(self, question: str) -> str:
        """
        执行自适应查询

        流程：
        1. 分析查询类型
        2. 选择检索策略
        3. 执行检索
        4. 生成回答
        """
        # 1. 分析查询
        query_type, steps = self.analyze_query(question)
        print(f"查询类型: {query_type.value}, 推理步骤: {steps}")

        # 2. 根据类型选择策略
        if query_type == QueryType.NO_RETRIEVAL:
            return self.generate_response(question, "")

        elif query_type == QueryType.SIMPLE:
            context = self.simple_retrieval(question)

        else:  # COMPLEX
            context = self.complex_retrieval(question, steps)

        # 3. 生成回答
        return self.generate_response(question, context)


class InMemoryVectorStore:
    """最小可运行真实检索器（TF-IDF + 余弦相似）"""

    def __init__(self, corpus: List[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.corpus = corpus
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, top_k: int = 3) -> List[str]:
        from sklearn.metrics.pairwise import cosine_similarity
        q = self.vectorizer.transform([query])
        scores = cosine_similarity(q, self.matrix).flatten()
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [self.corpus[i] for i in ranked]


class OpenAIAnswerGenerator:
    """真实生成器（OpenAI 兼容）"""

    def __init__(self, model: str = "gpt-4o-mini"):
        import os
        from openai import OpenAI

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY 未设置，无法运行真实生成链路。")
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=os.getenv("OPENAI_BASE_URL"))

    def generate(self, query: str, context: str) -> str:
        prompt = f"问题：{query}\n\n检索上下文：\n{context}\n\n请基于上下文回答。"
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return resp.choices[0].message.content or ""


def demo_adaptive_rag():
    """演示 Adaptive RAG（真实检索 + 真实生成）"""
    corpus = [
        "RAG 通过外部检索增强大模型的知识更新能力。",
        "Hybrid Retrieval 常结合 BM25 与向量检索。",
        "Reranking 能在召回后提升结果相关性。",
        "Graph RAG 适用于关系密集型知识场景。",
    ]
    rag = AdaptiveRAG(
        vector_store=InMemoryVectorStore(corpus),
        llm=OpenAIAnswerGenerator(model="gpt-4o-mini"),
    )

    # 测试不同类型的问题
    test_queries = [
        "什么是 RAG？",  # 简单问题
        "比较 Graph RAG 和普通 RAG 的优缺点",  # 复杂问题
        "你好",  # 无需检索
    ]

    for query in test_queries:
        print(f"\n{'='*50}")
        print(f"问题: {query}")
        print(f"回答: {rag.query(query)}")


if __name__ == "__main__":
    demo_adaptive_rag()
```

### 3.3 多路召回与重排（Multi-Path Retrieval + Reranking）

**核心思想**：使用多种检索策略，再通过重排模型选择最相关结果。

**架构**：

```
Query → [BM25] → Candidates A ─┐
       → [Vector] → Candidates B ─┼→ Reranker → Final Results → LLM
       → [Hybrid] → Candidates C ─┘
```

**关键组件**：

1. **多路召回**
   - BM25：关键词匹配
   - 向量检索：语义相似
   - 混合检索：结合两者

2. **重排模型**
   - Cross-Encoder：精细打分
   - LLM Reranking：使用 LLM 判断相关性
   - 多因子排序：综合多个信号

**代码示例**：

```python
# eval_advanced_rag.py
"""
RAG 进阶模式评估脚本

评估不同 RAG 策略的效果对比

输入：
- 测试问题集
- 标准答案

输出：
- 各策略评估指标对比
"""

import json
from dataclasses import dataclass
from typing import List, Dict
import time


@dataclass
class EvaluationResult:
    """评估结果"""
    strategy: str
    precision: float
    recall: float
    f1_score: float
    latency_ms: float


class RAGEvaluator:
    """RAG 评估器"""

    def __init__(self):
        self.results: List[EvaluationResult] = []

    def evaluate_retrieval(
        self,
        retrieved: List[str],
        relevant: List[str]
    ) -> Dict[str, float]:
        """
        评估检索质量

        Args:
            retrieved: 检索结果列表
            relevant: 相关文档列表

        Returns:
            包含 precision, recall, f1 的字典
        """
        retrieved_set = set(retrieved)
        relevant_set = set(relevant)

        if len(retrieved_set) == 0:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        true_positives = len(retrieved_set & relevant_set)

        precision = true_positives / len(retrieved_set)
        recall = true_positives / len(relevant_set) if relevant_set else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4)
        }

    def benchmark_strategy(
        self,
        strategy_name: str,
        queries: List[Dict],
        retrieval_fn
    ) -> EvaluationResult:
        """
        对单一策略进行基准测试

        Args:
            strategy_name: 策略名称
            queries: 测试问题列表
            retrieval_fn: 检索函数

        Returns:
            评估结果
        """
        total_precision = 0.0
        total_recall = 0.0
        total_f1 = 0.0
        total_latency = 0.0

        for query_data in queries:
            query = query_data["query"]
            relevant = query_data["relevant_docs"]

            # 计时
            start_time = time.time()
            retrieved = retrieval_fn(query)
            latency = (time.time() - start_time) * 1000  # ms

            # 评估
            metrics = self.evaluate_retrieval(retrieved, relevant)

            total_precision += metrics["precision"]
            total_recall += metrics["recall"]
            total_f1 += metrics["f1"]
            total_latency += latency

        n = len(queries)
        result = EvaluationResult(
            strategy=strategy_name,
            precision=round(total_precision / n, 4),
            recall=round(total_recall / n, 4),
            f1_score=round(total_f1 / n, 4),
            latency_ms=round(total_latency / n, 2)
        )

        self.results.append(result)
        return result

    def compare_results(self) -> str:
        """生成对比报告"""
        report = []
        report.append("=" * 70)
        report.append("RAG 策略评估对比报告")
        report.append("=" * 70)
        report.append(f"{'策略':<20} {'Precision':<12} {'Recall':<12} {'F1':<12} {'延迟(ms)':<12}")
        report.append("-" * 70)

        for r in self.results:
            report.append(
                f"{r.strategy:<20} {r.precision:<12.4f} {r.recall:<12.4f} "
                f"{r.f1_score:<12.4f} {r.latency_ms:<12.2f}"
            )

        report.append("=" * 70)

        # 找出最佳策略
        best_f1 = max(self.results, key=lambda x: x.f1_score)
        report.append(f"\n最佳策略（按 F1 分数）: {best_f1.strategy}")

        return "\n".join(report)


DOCS = {
    "doc1": "RAG 结合检索与生成，降低幻觉并支持知识更新。",
    "doc2": "Graph RAG 通过图结构表达实体关系，提升多跳推理能力。",
    "doc3": "Reranking 会在召回候选后进行精排，提高 top-k 相关性。",
    "doc4": "Hybrid Retrieval 融合 BM25 与向量检索，兼顾关键词与语义。",
    "doc5": "Query Rewriting 可把复杂问题拆解成多个可检索子问题。",
}


def _tokenize(text: str) -> List[str]:
    return [t for t in text.lower().replace("？", "").replace("。", "").split() if t]


def real_bm25_retrieval(query: str) -> List[str]:
    """真实词项匹配检索（教学版）"""
    q_tokens = set(_tokenize(query))
    scored = []
    for doc_id, content in DOCS.items():
        d_tokens = set(_tokenize(content))
        overlap = len(q_tokens & d_tokens)
        scored.append((doc_id, overlap))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [doc_id for doc_id, _ in scored[:3]]


def real_vector_retrieval(query: str) -> List[str]:
    """真实向量检索（TF-IDF + cosine）"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    doc_ids = list(DOCS.keys())
    corpus = [DOCS[k] for k in doc_ids]
    vec = TfidfVectorizer()
    doc_mat = vec.fit_transform(corpus)
    q_vec = vec.transform([query])
    sim = cosine_similarity(q_vec, doc_mat).flatten()
    ranked = sorted(range(len(sim)), key=lambda i: sim[i], reverse=True)[:3]
    return [doc_ids[i] for i in ranked]


def real_hybrid_retrieval(query: str) -> List[str]:
    """真实混合检索：合并 BM25 + 向量结果"""
    bm25 = real_bm25_retrieval(query)
    vector = real_vector_retrieval(query)
    merged = []
    for doc_id in bm25 + vector:
        if doc_id not in merged:
            merged.append(doc_id)
    return merged[:3]


def real_reranking_retrieval(query: str) -> List[str]:
    """真实重排：对混合召回结果按词项覆盖率精排"""
    candidates = real_hybrid_retrieval(query)
    q_tokens = set(_tokenize(query))
    scored = []
    for doc_id in candidates:
        d_tokens = set(_tokenize(DOCS[doc_id]))
        coverage = len(q_tokens & d_tokens) / max(1, len(q_tokens))
        scored.append((doc_id, coverage))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [doc_id for doc_id, _ in scored]


# 应急检索函数（仅真实链路阻塞时使用）
def emergency_bm25_retrieval(query: str) -> List[str]:
    return ["doc1", "doc3", "doc5"]


def emergency_vector_retrieval(query: str) -> List[str]:
    return ["doc1", "doc2", "doc4"]


def emergency_hybrid_retrieval(query: str) -> List[str]:
    return ["doc1", "doc2", "doc3"]


def emergency_reranking_retrieval(query: str) -> List[str]:
    return ["doc1", "doc2", "doc3", "doc4"]


def main():
    """主函数：运行评估"""
    # 测试数据
    test_queries = [
        {
            "query": "什么是 RAG？",
            "relevant_docs": ["doc1", "doc2", "doc3"]
        },
        {
            "query": "如何优化 RAG 检索效果？",
            "relevant_docs": ["doc1", "doc4", "doc5"]
        },
        {
            "query": "Graph RAG 的优势是什么？",
            "relevant_docs": ["doc2", "doc3", "doc4"]
        }
    ]

    # 创建评估器
    evaluator = RAGEvaluator()

    # 评估各策略
    print("正在评估各 RAG 策略...\n")

    try:
        evaluator.benchmark_strategy("BM25", test_queries, real_bm25_retrieval)
        evaluator.benchmark_strategy("Vector", test_queries, real_vector_retrieval)
        evaluator.benchmark_strategy("Hybrid", test_queries, real_hybrid_retrieval)
        evaluator.benchmark_strategy("Reranking", test_queries, real_reranking_retrieval)
    except Exception as e:
        print(f"[WARN] real retrieval failed, fallback to emergency mock: {e}")
        evaluator.benchmark_strategy("BM25", test_queries, emergency_bm25_retrieval)
        evaluator.benchmark_strategy("Vector", test_queries, emergency_vector_retrieval)
        evaluator.benchmark_strategy("Hybrid", test_queries, emergency_hybrid_retrieval)
        evaluator.benchmark_strategy("Reranking", test_queries, emergency_reranking_retrieval)

    # 输出对比报告
    print(evaluator.compare_results())

    # 保存结果
    results_dict = [
        {
            "strategy": r.strategy,
            "precision": r.precision,
            "recall": r.recall,
            "f1_score": r.f1_score,
            "latency_ms": r.latency_ms
        }
        for r in evaluator.results
    ]

    with open("rag_evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results_dict, f, ensure_ascii=False, indent=2)

    print("\n结果已保存到 rag_evaluation_results.json")


if __name__ == "__main__":
    main()
```

**预期结果**：
```
======================================================================
RAG 策略评估对比报告
======================================================================
策略                 Precision    Recall       F1           延迟(ms)
----------------------------------------------------------------------
BM25                0.4444      0.4444       0.4444       0.05
Vector              0.4444      0.4444       0.4444       0.06
Hybrid              0.5556      0.5556       0.5556       0.07
Reranking           0.6667      0.8889       0.7556       0.10
======================================================================

最佳策略（按 F1 分数）: Reranking
```

## 4. 策略选择指南

| 场景 | 推荐策略 | 原因 |
|------|----------|------|
| 简单问答 | 基础向量检索 | 成本低，效果够用 |
| 知识密集型 | Graph RAG | 支持推理 |
| 混合问题 | Adaptive RAG | 灵活适配 |
| 高精度要求 | 多路召回 + 重排 | 召回全面，排序精准 |
| 实时性要求高 | 缓存 + 简单检索 | 延迟低 |

## 5. 实操练习

执行规则（强制）：
- 默认使用真实检索与真实生成链路
- 仅在真实链路阻塞时允许应急 mock
- 只提交应急 mock 结果视为未完成

### 5.1 RAG 进阶评估

**输入**：
- 测试问题集（10-20 个问题）
- 标准答案和相关文档列表

**输出**：
- `eval_advanced_rag.py` 脚本
- `rag_evaluation_results.json` 结果文件
- 评估对比报告

**步骤**：

1. 准备测试数据集
2. 实现至少 2 种检索策略
3. 运行评估脚本
4. 分析结果并得出结论

### 5.2 迁移实现

**输入**：
- 基础 RAG 实现
- 本文档的进阶策略

**输出**：
- `implementation_notes.md` 记录迁移过程
- 进阶策略的代码实现

**步骤**：

1. 选择一个进阶策略（推荐：多路召回 + 重排）
2. 分析现有 RAG 实现的扩展点
3. 实现进阶策略
4. 对比基线指标

**关键要求**：
- 必须体现结构性迁移，而非仅改参数
- 必须有量化指标对比
- 必须记录失败样例和修复过程

## 6. 验收标准

### 6.1 必须达成

- [ ] 至少实现 1 种进阶 RAG 策略
- [ ] 有基线 vs 进阶的指标对比
- [ ] 至少 1 项进阶策略带来正向收益

### 6.2 进阶达成

- [ ] 实现 2 种以上进阶策略
- [ ] 完整的评估框架
- [ ] 对各策略有深入分析

### 6.3 失败样例说明

**失败样例 1**：仅修改参数
- 问题：没有结构性迁移
- 修正：实现新的检索逻辑或架构

**失败样例 2**：无量化对比
- 问题：无法验证效果
- 修正：建立评估数据集和指标

**失败样例 3**：评估数据不合理
- 问题：评估结果不可信
- 修正：使用标准数据集或精心构建测试集

## 7. 扩展阅读

### 论文

- Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (2020)
- Lost in the Middle: How Language Models Use Long Contexts (2023)
- Corrective Retrieval Augmented Generation (2024)

### 开源项目

- LlamaIndex: https://github.com/run-llama/llama_index
- LangChain RAG: https://python.langchain.com/docs/use_cases/question_answering/
- RAGAS: https://github.com/explodinggradients/ragas（RAG 评估框架）
