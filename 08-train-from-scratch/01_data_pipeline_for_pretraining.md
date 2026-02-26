# 预训练数据管线

## 1. 学习目标

- 让数据处理可复现可追踪

## 2. 流程

采集 -> 清洗 -> 去重 -> 过滤 -> 统计 -> 版本化。

## 3. 实操命令

```bash
python data_pipeline.py --input raw_corpus --output processed_corpus
```

预期结果：输出处理后语料和统计报告。

## 4. 验收标准

- 重跑结果一致
