# 阶段 4：AI 使用与 API 工程接入（第 13-16 周）

## 阶段目标

- 会用现成 AI 工具解决学习与工作任务
- 能通过代码接入大模型 API 开发应用
- 理解工具调用、函数调用、基础安全与监控
- 通过迁移实现证明“能设计并落地 AI API 工程”，而不是复制脚本

## 学习重点

- 模型选型方法（质量/延迟/成本/隐私）
- API 调用可靠性（重试、超时、流式）
- 工具调用安全边界（参数校验、白名单）
- 后端服务化与日志可观测
- 成本归因与优化

## 阶段交付物（建议）

- `model_selection_table.md`
- `api_client_transfer.py`
- `tool_calling_transfer.py`
- `app/main_transfer.py` + `app/services/llm_client_transfer.py`
- `app.log` + `cost_report_transfer.py`
- `cost_optimization_notes.md`
- `real_api_validation_report.md`（真实 API 最小验证；若阻塞需写阻塞说明与补测计划）
- `implementation_notes.md`（可按章节拆分命名）

## 说明

- 本阶段文档默认先用 mock 模式跑通工程流程
- 接入真实 API 时只替换 `llm_client` 层，其他评测与日志流程不变

## 作业标准

本阶段采用“双轨结构”：

1. 教学轨：提供完整演示脚本，确保你理解机制与工程链路。
2. 作业轨：必须完成迁移实现（变更任务约束/接口/评测方式），不能直接复制教学脚本通过。

反复制条款（强制）：

- 仅改参数（如重试次数、端口、提示词）不算通过。
- 与教学脚本核心函数近似同构且无实质结构改动，不算通过。
- 每章必须提交实现说明（`implementation_notes.md` 或 `implementation_notes_ch*.md`），包含：
  - 与教学脚本的结构差异
  - 至少 1 次失败尝试与修复
  - 迁移约束如何被满足
  - 真实 API 验证记录（成功/失败样本与环境信息）

## 阶段量化验收清单

满足以下条件可判定“阶段 4 通过”：

1. 每章有迁移实现脚本（不是只改参数）
2. 每章有可执行产物（报告/日志/图表/服务接口）
3. API 接入章节：
- 连续调用 50 次，失败率 <= 5%
- 记录重试 attempt，并输出失败分布统计
4. 真实 API 最小验证（必选，不可 mock-only 通过）：
- 至少 20 次真实 API 调用（同一环境、同一报告周期）
- 输出真实成功率、错误分类、P50/P95 延迟、真实成本样本
- 若无 `LLM_API_KEY`，必须提交阻塞说明与补测计划，阶段最多判定 `conditional pass`
5. 工具调用章节：
- 至少 20 条评测样本，工具路由命中率 >= 90%
- 至少 5 条对抗输入，越权调用拦截率 = 100%
6. 后端章节：
- 至少 2 个接口可用，含 request_id 追踪
- 错误请求日志覆盖率 >= 95%
7. 成本与安全章节：
- 成本报告包含路径级聚合、预算告警
- 至少 1 个自定义综合指标（例如 quality-cost score）

## 评分权重与通过阈值

- Correctness（功能正确性）：30%
- Independent transfer implementation（自主迁移实现）：40%
- Analysis and explanation（分析解释）：20%
- Engineering hygiene（工程规范）：10%

通过阈值：

- `>=85`: pass
- `70-84`: conditional pass（需修复后复检）
- `<70`: fail

## 知识点清单

- `01_ai_tools_and_model_selection.md`
- `02_llm_api_integration.md`
- `03_function_calling_and_tool_use.md`
- `04_ai_app_backend_design.md`
- `05_safety_cost_observability.md`

## 作业提交物最低要求（自动补充）

- 每个作业必须包含：输入、输出、关键步骤、验收标准、失败样例说明。
- 每个报告型文件必须包含：结论、证据、问题、改进计划。
- 禁止仅改参数的“伪完成”，必须体现结构性迁移或实现差异。

## 阶段综合作业（自动补充）

- 覆盖当前阶段核心能力，并复用前置阶段已学技能。
- 输出完整证据链：命令、结果、失败修复、复盘结论。
- 通过条件：可复现、可解释、可审查。

## 可量化验收（自动补充）

- 文档可执行性完成率 >= 90%
- 关键阻塞数量 = 0
- 作业清晰度 >= 8/10
- 目标对齐度 >= 85/100

## 运行说明与常见错误（自动补充）

- 若命令中包含多行 `printf` 片段，请改为单行写法再执行。
- 若 `python -m pytest -q` 提示 `no tests ran`，先确认 `tests/` 目录与测试文件已创建。
- 若出现 `FileNotFoundError`（如 `tests/test_text_stats.py`），先补齐缺失文件后再执行编译/测试命令。
- 推荐执行顺序：先创建目录/脚本，再运行校验命令（`py_compile` / `pytest`）。
