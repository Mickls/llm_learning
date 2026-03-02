# Stage 06: AI 接入机器人（第 22-25 周）

## 阶段目标

- 理解机器人系统分层（感知、决策、控制）
- 学会把 LLM/VLM 能力接入机器人任务链路
- 先仿真验证，再考虑实机落地

## 核心能力目标

完成本阶段后，学习者应具备：

1. 理解 ROS2 基础与机器人通信机制（或仿真替代方案）
2. 理解视觉感知与多模态理解在机器人中的应用
3. 理解任务规划与动作执行闭环
4. 理解边缘部署与实时性约束
5. 能在仿真环境实现最小闭环 demo

## 知识点清单

| 序号 | 文档 | 主题 | 预计时长 |
|------|------|------|----------|
| 01 | `01_ros2_and_robot_system_basics.md` | ROS2 与机器人系统基础 | 1 周 |
| 02 | `02_perception_vlm_for_robotics.md` | 感知与 VLM 在机器人中的应用 | 1 周 |
| 03 | `03_llm_task_planning_and_control.md` | LLM 任务规划与控制桥接 | 1 周 |
| 04 | `04_edge_deployment_and_realtime.md` | 边缘部署与实时性约束 | 0.5 周 |
| 05 | `05_project_robot_ai_assistant.md` | 阶段项目：机器人 AI 助手 | 0.5 周 |

## 环境准备

### 必需依赖

```bash
# 创建虚拟环境
python -m venv venv_robotics
source venv_robotics/bin/activate  # Linux/macOS
# 或 venv_robotics\Scripts\activate  # Windows

# 安装核心依赖
pip install pybullet numpy opencv-python pillow matplotlib

# 验证安装
python -c "import pybullet; import cv2; import numpy; print('All dependencies OK')"
```

### 可选依赖（ROS2）

**macOS 用户注意**：ROS2 在 macOS 上安装较为复杂，本阶段提供 PyBullet 仿真替代方案。若已安装 ROS2，可参考官方文档：https://docs.ros.org/en/humble/Installation.html

```bash
# 检查 ROS2 是否可用（可选）
ros2 topic list 2>/dev/null && echo "ROS2 available" || echo "ROS2 not available, using PyBullet simulation"
```

## 实战项目

在仿真环境实现"语音指令 -> 规划 -> 执行 -> 反馈"完整闭环。

## 阶段验收标准

- 能解释 AI 在机器人中的角色边界
- 能完成一个最小闭环 demo
- 代码可执行，命令可验证
- 至少 3 个场景可稳定复现

## 文档可执行性要求

- 文档可执行性完成率 >= 90%
- 关键阻塞数量 = 0
- 作业清晰度 >= 8/10
- 目标对齐度 >= 85/100

## 作业提交物最低要求

- 每个作业必须包含：输入、输出、关键步骤、验收标准、失败样例说明
- 每个报告型文件必须包含：结论、证据、问题、改进计划
- 禁止仅改参数的"伪完成"，必须体现结构性迁移或实现差异

## 常见问题与排查

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| `pybullet` 导入失败 | 未安装或虚拟环境未激活 | 运行 `pip install pybullet` |
| `cv2` 模块不存在 | OpenCV 未安装 | 运行 `pip install opencv-python` |
| 仿真窗口无法显示 | 无 GUI 环境 | 使用 `pybullet.DIRECT` 模式 |
| ROS2 命令不可用 | 未安装或未 source | 使用 PyBullet 替代方案 |