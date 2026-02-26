# LoRA / QLoRA 微调

## 1. 学习目标

- 完成一次参数高效微调

## 2. 执行步骤

1. 准备指令数据
2. 设置超参数
3. 启动训练
4. 加载 adapter 推理

## 3. 实操命令

```bash
python finetune_lora.py --config configs/lora.yaml
```

预期结果：输出 adapter 权重目录。

自检：

```bash
ls -la outputs/adapters/
```

## 4. 验收标准

- 微调后指标高于基座
