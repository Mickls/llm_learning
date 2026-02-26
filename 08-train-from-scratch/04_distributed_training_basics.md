# 分布式训练基础

## 1. 学习目标

- 理解并行训练基本策略

## 2. 核心概念

- Data Parallel
- Model Parallel
- 混合精度

## 3. 实操命令

```bash
python estimate_training_cost.py --model-size 1B
```

预期结果：输出 GPU 数量、训练时长、成本估算。

## 4. 验收标准

- 能给资源预算数量级判断
