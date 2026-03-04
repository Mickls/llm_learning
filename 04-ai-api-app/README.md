# 阶段 4：AI 使用与 API 工程接入（第 13-16 周）

## 阶段目标

完成本阶段后，你应该能：

1. 能进行模型选型（质量/延迟/成本/隐私）
2. 能实现可靠的 API 调用（重试、超时、流式）
3. 能实现工具调用并设置安全边界
4. 能构建后端服务并实现日志可观测
5. 能进行成本归因与优化
6. 能通过迁移实现证明自主构建能力

## 需要掌握的内容

| 章节 | 核心内容 | 预计时间 |
|------|---------|---------|
| `01_ai_tools_and_model_selection.md` | 模型选型四维决策、硬约束过滤、加权评分 | 2-3 天 |
| `02_llm_api_integration.md` | API 调用可靠性、重试/超时/流式、真实 API 验证 | 2-3 天 |
| `03_function_calling_and_tool_use.md` | 工具路由、参数校验、白名单防御、对抗评测 | 2-3 天 |
| `04_ai_app_backend_design.md` | FastAPI 服务化、请求追踪、错误日志闭环 | 2-3 天 |
| `05_safety_cost_observability.md` | 成本聚合、预算告警、自定义综合指标 | 1-2 天 |

## 阶段交付物

完成本阶段后，你需要提交以下产物：

| 文件名 | 说明 | 来源章节 |
|--------|------|---------|
| `model_selection_table.md` | 模型选型评分表 | 第 1 章 |
| `model_selection_notes.md` | 选型决策说明 | 第 1 章 |
| `benchmark_models_transfer.py` | 模型选型迁移脚本 | 第 1 章 |
| `api_client_transfer.py` | API 调用迁移脚本 | 第 2 章 |
| `api_failure_rate.md` | API 失败分布统计 | 第 2 章 |
| `real_api_validation_report.md` | 真实 API 验证报告 | 第 2 章 |
| `tool_calling_transfer.py` | 工具调用迁移脚本 | 第 3 章 |
| `tool_eval_set.json` | 工具评测集 | 第 3 章 |
| `tool_calling_eval.md` | 工具调用评测报告 | 第 3 章 |
| `app/main_transfer.py` | 后端服务迁移版 | 第 4 章 |
| `app/services/llm_client_transfer.py` | LLM 客户端迁移版 | 第 4 章 |
| `backend_design_notes.md` | 后端设计说明 | 第 4 章 |
| `app.log` | 服务运行日志 | 第 4 章 |
| `cost_report_transfer.py` | 成本分析迁移脚本 | 第 5 章 |
| `cost_optimization_notes.md` | 成本优化建议 | 第 5 章 |
| `implementation_notes.md` | 实现说明文档（每章必须） | 全部章节 |

## 双轨结构说明

本阶段采用"双轨结构"：

### 教学轨

- 文档提供完整可运行的演示脚本
- 帮助你理解核心机制和工程链路
- 可以直接运行验证理解

### 作业轨

- 你必须实现一个"迁移任务版本"
- 不可直接复用教学脚本通过
- 必须体现结构性差异或实现创新

## 反复制条款（强制）

若作业核心函数与教学脚本同构且无实质改动，判定未通过。

每节必须提交实现说明文档（可用统一文件名 `implementation_notes.md`，也可按章节拆分），说明：

1. 你改了哪些任务约束/输入输出/评测方式
2. 你的实现与教学脚本的关键结构差异
3. 至少 1 次失败调试记录与修复
4. 真实 API 验证记录（成功/失败样本与环境信息）

## 真实 API 验证要求（强制）

本阶段必须有真实 API 验证，不可仅用 mock 通过：

| 要求项 | 阈值 | 说明 |
|--------|------|------|
| 真实 API 调用次数 | >= 20 次 | 同一环境、同一报告周期 |
| 成功率记录 | 必须输出 | 成功次数 / 总次数 |
| 错误分类 | 必须输出 | timeout/429/5xx/其他 |
| 延迟统计 | 必须输出 | P50、P95 |
| 成本样本 | 必须输出 | 或说明估算方法 |

### API 配置

```bash
export Ali_BAI_LIAN_API_KEY="your_api_key"
export LLM_BASE_URL="https://coding.dashscope.aliyuncs.com/v1"
```

若当前环境没有 API Key：

- 在报告中明确写"阻塞原因 + 计划补测时间 + 目标环境"
- 当前轮次必须判定 `rework_content`，补测后再进入评审

## 阶段量化验收

满足以下条件可判定"阶段 4 通过"：

| Gate | Threshold | Description |
|------|-----------|-------------|
| 文档可执行性完成率 | >= 90% | 文档中的命令和代码可执行比例 |
| 关键阻塞数量 | = 0 | 无阻塞性问题 |
| 作业清晰度 | >= 8/10 | 作业要求明确可执行 |
| 目标对齐度 | >= 85/100 | 内容与目标对齐 |

### 必要证据

| 验收项 | 阈值 | 说明 |
|--------|------|------|
| 每章迁移实现脚本 | 是 | 不是仅改参数 |
| 每章可执行产物 | 是 | 报告/日志/图表/服务接口 |
| API 连续调用 50 次 | 失败率 <= 5% | 记录重试 attempt |
| 真实 API 验证 | >= 20 次 | 仅统计真实调用 |
| 工具路由命中率 | >= 90% | 评测样本 >= 20 条 |
| 对抗拦截率 | = 100% | 对抗样本 >= 5 条 |
| 后端接口可用 | >= 2 个 | 含 request_id 追踪 |
| 错误日志覆盖率 | >= 95% | 所有失败请求写日志 |
| 成本路径聚合 | 是 | 含预算告警 |
| 自定义综合指标 | >= 1 个 | 参与优化决策 |

### 建议评分权重

| 维度 | 权重 |
|------|------|
| 正确性 | 30% |
| 自主实现与迁移 | 40% |
| 分析与解释 | 20% |
| 工程规范 | 10% |

## 前置条件

完成本阶段前，请确保：

- 已完成 Stage 01（Python 基础、Git 工作流）
- 已完成 Stage 02（监督学习、PyTorch 基础）
- 已完成 Stage 03（深度学习、LLM 原理）
- 有基础 Python 和 API 概念
- 有可用的 API Key（阿里云百炼）

## 环境依赖

```bash
# 核心依赖
pip install fastapi uvicorn pydantic

# 可选依赖（用于真实 API 调用）
pip install openai
```

## 常见问题

| 问题 | 处理方法 |
|------|---------|
| API Key 不可用 | 仅允许应急 mock 保持学习连续性；必须补齐真实验证后再通过 |
| API 调用费用 | 使用小模型、短 prompt 控制成本 |
| 网络访问失败 | 检查网络环境，使用国内 API |
| 服务端口冲突 | 更换端口 `uvicorn app.main:app --port 8001` |

## 知识点清单

- [ ] 模型选型四维决策（质量/延迟/成本/隐私）
- [ ] 硬约束过滤与加权评分
- [ ] API 调用可靠性（重试、超时、流式）
- [ ] 指数退避与 jitter
- [ ] 工具路由与参数校验
- [ ] 白名单防御机制
- [ ] FastAPI 服务化
- [ ] 请求追踪与错误日志
- [ ] 成本聚合与预算告警
- [ ] 自定义综合指标设计

## 阶段综合作业

完成全部章节后，综合应用本阶段所学：

1. 构建一个完整的 AI API 应用（模型选型 + API 调用 + 工具集成 + 后端服务）
2. 完成真实 API 验证并输出完整报告
3. 实现成本监控与优化闭环
4. 提交完整的 `implementation_notes.md`

## 自检命令

完成本阶段后，运行以下命令确认达成：

```bash
# 检查产物文件
ls -la *.md *.py
ls -la app/

# 检查关键产物
cat implementation_notes.md | head -50
cat real_api_validation_report.md | head -30

# 检查服务可用性
curl http://127.0.0.1:8000/docs
```

预期结果：

- 所有 `.py` 脚本可执行
- 所有 `.md` 报告文件存在且内容完整
- `implementation_notes.md` 包含每章的迁移说明
- `real_api_validation_report.md` 包含真实 API 验证结果

## 知识点与作业映射表

| 知识点文档 | 核心作业 | 验收证据 |
|-----------|---------|---------|
| 01_ai_tools_and_model_selection.md | 模型选型决策 | `benchmark_models_transfer.py`, `model_selection_table.md` |
| 02_llm_api_integration.md | API 调用封装 | `api_client_transfer.py`, `api_failure_rate.md`, `real_api_validation_report.md` |
| 03_function_calling_and_tool_use.md | 工具调用评测 | `tool_calling_transfer.py`, `tool_eval_set.json`, `tool_calling_eval.md` |
| 04_ai_app_backend_design.md | 后端服务设计 | `app/main_transfer.py`, `app.log`, `backend_design_notes.md` |
| 05_safety_cost_observability.md | 成本分析优化 | `cost_report_transfer.py`, `cost_optimization_notes.md` |

## 通过条件

- 文档可执行性完成率 >= 90%
- 关键阻塞数量 = 0
- 作业清晰度 >= 8/10
- 目标对齐度 >= 85/100
