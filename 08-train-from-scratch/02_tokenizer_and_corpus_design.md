# Tokenizer 与语料设计

## 1. 学习目标

- 训练 tokenizer 并评估覆盖率

## 2. 关键点

- 词表大小影响压缩率与泛化
- 语料质量影响 tokenizer 质量

## 3. 实操命令

```bash
python train_tokenizer.py --vocab-size 32000
```

预期结果：生成 tokenizer 文件和统计指标。

## 4. 验收标准

- 能解释词表大小选择理由
