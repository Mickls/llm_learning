# 本地推理栈搭建

## 1. 学习目标

- 在本地启动模型服务并调用

## 2. 实操命令

```bash
ollama serve
ollama run llama3
curl http://localhost:11434/api/tags
```

命令作用：

- 启动服务
- 拉起模型
- 检查服务模型列表

预期结果：第三条命令返回模型清单 JSON。

## 3. 验收标准

- 连续调用稳定
