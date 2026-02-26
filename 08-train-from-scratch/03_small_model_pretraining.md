# 小模型预训练

## 1. 学习目标

- 跑通 tiny 模型预训练

## 2. 实操命令

```bash
python pretrain_tiny_model.py --config configs/tiny.yaml
```

预期结果：

- loss 持续下降
- 周期性 checkpoint 保存

自检：

```bash
ls -la checkpoints/
```

## 3. 验收标准

- 训练中断后可恢复
