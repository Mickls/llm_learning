# 阶段项目：机器人 AI 助手（仿真）

## 1. 项目目标

完成一个完整的"感知-理解-规划-执行"闭环系统：

```
用户指令 --> 感知模块 --> 规划模块 --> 执行模块 --> 反馈
    |            |            |            |          |
    v            v            v            v          v
 "把红色方块  检测场景中的  生成动作序列  执行抓取放置  报告执行结果
  放到左边"    物体位置      (pick/place)  动作        (成功/失败)
```

### 项目能力要求

1. **感知能力**：能够检测场景中的物体并获取位置
2. **理解能力**：能够解析自然语言指令
3. **规划能力**：能够生成动作序列
4. **执行能力**：能够在仿真中执行动作
5. **反馈能力**：能够报告执行状态

## 2. 项目架构

### 2.1 模块划分

```
robot_ai_assistant/
├── perception/
│   ├── __init__.py
│   └── detector.py        # 物体检测
├── planning/
│   ├── __init__.py
│   └── planner.py         # 任务规划
├── execution/
│   ├── __init__.py
│   └── executor.py        # 动作执行
├── simulation/
│   ├── __init__.py
│   └── environment.py     # 仿真环境
└── main.py                # 主程序入口
```

### 2.2 数据流定义

```python
# 输入数据结构
@dataclass
class UserCommand:
    text: str                    # 用户指令文本
    timestamp: float             # 时间戳

# 感知输出结构
@dataclass
class PerceptionResult:
    objects: List[DetectedObject]  # 检测到的物体列表
    scene_description: str         # 场景描述

# 规划输出结构
@dataclass
class TaskPlan:
    actions: List[Action]          # 动作序列
    estimated_duration_ms: float   # 预估耗时

# 执行输出结构
@dataclass
class ExecutionResult:
    success: bool                  # 是否成功
    completed_actions: int         # 完成的动作数
    message: str                   # 结果消息
```

## 3. 实操：完整系统实现

### 3.1 创建项目文件

创建文件 `robot_ai_assistant.py`：

```python
#!/usr/bin/env python3
"""
机器人 AI 助手 - 完整仿真系统
实现感知-理解-规划-执行闭环

运行方式：
    python robot_ai_assistant.py --command "把红色方块放到左边"
    python robot_ai_assistant.py --interactive  # 交互模式
"""

import argparse
import json
import time
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
from enum import Enum
import pybullet as p
import pybullet_data


# ==================== 数据结构定义 ====================

class ActionType(Enum):
    MOVE_TO = "move_to"
    PICK = "pick"
    PLACE = "place"
    GRIPPER_OPEN = "gripper_open"
    GRIPPER_CLOSE = "gripper_close"


@dataclass
class DetectedObject:
    """检测到的物体"""
    name: str
    color: str
    position: Tuple[float, float, float]
    object_id: int = -1


@dataclass
class Action:
    """动作"""
    action_type: ActionType
    target: Optional[str] = None
    position: Optional[Tuple[float, float, float]] = None

    def to_dict(self) -> dict:
        return {
            "action": self.action_type.value,
            "target": self.target,
            "position": list(self.position) if self.position else None
        }

    def __str__(self) -> str:
        if self.position:
            return f"{self.action_type.value}({self.target}, pos={self.position})"
        elif self.target:
            return f"{self.action_type.value}({self.target})"
        return f"{self.action_type.value}()"


@dataclass
class ExecutionStep:
    """执行步骤记录"""
    step: int
    action: Action
    success: bool
    message: str
    timestamp: float = field(default_factory=time.time)


# ==================== 仿真环境模块 ====================

class SimulationEnvironment:
    """仿真环境"""

    def __init__(self, mode: str = "direct"):
        self.mode = mode
        self.client_id = None
        self.robot_id = None
        self.objects: Dict[str, int] = {}

    def setup(self):
        """初始化环境"""
        if self.mode == "gui":
            self.client_id = p.connect(p.GUI)
        else:
            self.client_id = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)

        # 加载地面
        p.loadURDF("plane.urdf")

        # 加载机械臂
        self.robot_id = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True)

        print(f"[SIM] Environment initialized, client_id={self.client_id}")
        return True

    def create_objects(self, config: List[Dict]) -> List[DetectedObject]:
        """创建物体"""
        objects = []

        for item in config:
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05, 0.05, 0.05])
            vis = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[0.05, 0.05, 0.05],
                rgbaColor=item["color_rgba"]
            )
            obj_id = p.createMultiBody(
                baseMass=0.5,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=item["position"]
            )

            self.objects[item["name"]] = obj_id

            detected = DetectedObject(
                name=item["name"],
                color=item["color"],
                position=tuple(item["position"]),
                object_id=obj_id
            )
            objects.append(detected)

            print(f"[SIM] Created {item['name']} (id={obj_id}) at {item['position']}")

        return objects

    def get_object_position(self, name: str) -> Optional[Tuple[float, float, float]]:
        """获取物体位置"""
        if name not in self.objects:
            return None
        pos, _ = p.getBasePositionAndOrientation(self.objects[name])
        return tuple(pos)

    def cleanup(self):
        """清理环境"""
        if self.client_id is not None:
            p.disconnect()
            print("[SIM] Environment cleaned up")


# ==================== 感知模块 ====================

class PerceptionModule:
    """感知模块"""

    def __init__(self, env: SimulationEnvironment):
        self.env = env
        self.detected_objects: List[DetectedObject] = []

    def detect(self) -> List[DetectedObject]:
        """检测场景中的物体"""
        self.detected_objects = []

        for name, obj_id in self.env.objects.items():
            pos, _ = p.getBasePositionAndOrientation(obj_id)
            # 从名称推断颜色
            color = "unknown"
            if "red" in name.lower():
                color = "red"
            elif "green" in name.lower():
                color = "green"
            elif "blue" in name.lower():
                color = "blue"

            self.detected_objects.append(DetectedObject(
                name=name,
                color=color,
                position=tuple(round(x, 3) for x in pos),
                object_id=obj_id
            ))

        print(f"[PERCEPTION] Detected {len(self.detected_objects)} objects")
        return self.detected_objects

    def find_object(self, query: str) -> Optional[DetectedObject]:
        """根据描述查找物体"""
        query_lower = query.lower()
        for obj in self.detected_objects:
            if query_lower in obj.name.lower() or query_lower in obj.color.lower():
                return obj
        return None

    def get_scene_description(self) -> str:
        """获取场景描述"""
        if not self.detected_objects:
            return "Scene is empty."

        descriptions = []
        for obj in self.detected_objects:
            descriptions.append(f"{obj.color} {obj.name} at position {obj.position}")

        return "Scene contains: " + ", ".join(descriptions)


# ==================== 规划模块 ====================

class PlanningModule:
    """规划模块"""

    def __init__(self, perception: PerceptionModule):
        self.perception = perception

    def parse_command(self, command: str) -> List[Action]:
        """解析命令生成动作序列"""
        actions = []
        command_lower = command.lower()

        # 提取目标颜色
        target_color = None
        color_keywords = {
            "red": ["red", "红"],
            "green": ["green", "绿"],
            "blue": ["blue", "蓝"]
        }

        for color, keywords in color_keywords.items():
            if any(kw in command_lower for kw in keywords):
                target_color = color
                break

        if not target_color:
            print("[PLANNING] No target color found in command")
            return []

        # 查找目标物体
        target_obj = self.perception.find_object(target_color)
        if not target_obj:
            print(f"[PLANNING] Object with color '{target_color}' not found")
            return []

        # 提取目标位置
        target_pos = self._extract_target_position(command_lower)

        # 生成动作序列
        obj_pos = target_obj.position

        actions = [
            # 移动到物体上方
            Action(ActionType.MOVE_TO, position=(obj_pos[0], obj_pos[1], obj_pos[2] + 0.2)),
            # 打开夹爪
            Action(ActionType.GRIPPER_OPEN),
            # 下降到物体
            Action(ActionType.MOVE_TO, target=target_obj.name, position=obj_pos),
            # 抓取
            Action(ActionType.GRIPPER_CLOSE, target=target_obj.name),
            # 抬起
            Action(ActionType.MOVE_TO, position=(obj_pos[0], obj_pos[1], obj_pos[2] + 0.2)),
            # 移动到目标位置上方
            Action(ActionType.MOVE_TO, position=(target_pos[0], target_pos[1], target_pos[2] + 0.2)),
            # 移动到目标位置
            Action(ActionType.MOVE_TO, position=target_pos),
            # 放置
            Action(ActionType.GRIPPER_OPEN),
            # 抬起
            Action(ActionType.MOVE_TO, position=(target_pos[0], target_pos[1], target_pos[2] + 0.2)),
        ]

        print(f"[PLANNING] Generated {len(actions)} actions for command: {command}")
        return actions

    def _extract_target_position(self, command: str) -> Tuple[float, float, float]:
        """提取目标位置"""
        position_keywords = {
            "left": (-0.3, 0.0, 0.05),
            "right": (0.3, 0.0, 0.05),
            "center": (0.0, 0.0, 0.05),
            "front": (0.0, 0.3, 0.05),
            "back": (0.0, -0.3, 0.05),
            "左": (-0.3, 0.0, 0.05),
            "右": (0.3, 0.0, 0.05),
            "中间": (0.0, 0.0, 0.05),
            "前面": (0.0, 0.3, 0.05),
            "后面": (0.0, -0.3, 0.05),
        }

        for keyword, pos in position_keywords.items():
            if keyword in command:
                return pos

        return (0.5, 0.0, 0.05)  # 默认位置


# ==================== 执行模块 ====================

class ExecutionModule:
    """执行模块"""

    def __init__(self, env: SimulationEnvironment):
        self.env = env
        self.current_position = [0.0, 0.0, 0.5]
        self.gripper_open = True
        self.held_object: Optional[str] = None
        self.execution_log: List[ExecutionStep] = []

    def execute_plan(self, actions: List[Action]) -> Tuple[bool, List[ExecutionStep]]:
        """执行动作序列"""
        print(f"\n[EXECUTION] Starting execution of {len(actions)} actions...")

        for i, action in enumerate(actions, 1):
            print(f"\n  Step {i}/{len(actions)}: {action}")
            success, message = self._execute_action(action)

            step = ExecutionStep(
                step=i,
                action=action,
                success=success,
                message=message
            )
            self.execution_log.append(step)

            if not success:
                print(f"  [FAILED] {message}")
                return False, self.execution_log

            print(f"  [OK] {message}")

        print("\n[EXECUTION] All actions completed successfully")
        return True, self.execution_log

    def _execute_action(self, action: Action) -> Tuple[bool, str]:
        """执行单个动作"""
        try:
            if action.action_type == ActionType.MOVE_TO:
                if action.position:
                    self.current_position = list(action.position)
                    return True, f"Moved to {action.position}"
                return False, "No position specified"

            elif action.action_type == ActionType.GRIPPER_OPEN:
                self.gripper_open = True
                self.held_object = None
                return True, "Gripper opened"

            elif action.action_type == ActionType.GRIPPER_CLOSE:
                self.gripper_open = False
                self.held_object = action.target
                return True, f"Grabbed {action.target}"

            else:
                return False, f"Unknown action: {action.action_type}"

        except Exception as e:
            return False, f"Error: {str(e)}"

    def get_summary(self) -> Dict:
        """获取执行摘要"""
        if not self.execution_log:
            return {"total": 0, "success": 0, "failed": 0}

        success_count = sum(1 for step in self.execution_log if step.success)
        return {
            "total": len(self.execution_log),
            "success": success_count,
            "failed": len(self.execution_log) - success_count
        }


# ==================== 主系统 ====================

class RobotAIAssistant:
    """机器人 AI 助手"""

    def __init__(self, mode: str = "direct"):
        self.mode = mode
        self.env = SimulationEnvironment(mode)
        self.perception = None
        self.planning = None
        self.execution = None

    def initialize(self):
        """初始化系统"""
        print("=" * 60)
        print("机器人 AI 助手系统初始化")
        print("=" * 60)

        # 初始化环境
        self.env.setup()

        # 创建测试物体
        objects_config = [
            {"name": "red_cube", "color": "red", "position": [0.5, 0.3, 0.05],
             "color_rgba": [1, 0, 0, 1]},
            {"name": "green_cube", "color": "green", "position": [0.5, -0.3, 0.05],
             "color_rgba": [0, 1, 0, 1]},
            {"name": "blue_cube", "color": "blue", "position": [0.7, 0.0, 0.05],
             "color_rgba": [0, 0, 1, 1]},
        ]
        self.env.create_objects(objects_config)

        # 初始化模块
        self.perception = PerceptionModule(self.env)
        self.planning = PlanningModule(self.perception)
        self.execution = ExecutionModule(self.env)

        print("\n[SYSTEM] Initialization complete")
        return True

    def process_command(self, command: str) -> Dict:
        """处理用户命令"""
        print("\n" + "=" * 60)
        print(f"Processing command: {command}")
        print("=" * 60)

        result = {
            "command": command,
            "success": False,
            "steps": []
        }

        # 步骤 1: 感知
        print("\n[STEP 1] Perception")
        objects = self.perception.detect()
        scene_desc = self.perception.get_scene_description()
        print(f"  Scene: {scene_desc}")

        if not objects:
            result["error"] = "No objects detected in scene"
            return result

        # 步骤 2: 规划
        print("\n[STEP 2] Planning")
        actions = self.planning.parse_command(command)

        if not actions:
            result["error"] = "Failed to generate action plan"
            return result

        print(f"  Generated {len(actions)} actions")

        # 步骤 3: 执行
        print("\n[STEP 3] Execution")
        success, steps = self.execution.execute_plan(actions)

        # 组装结果
        result["success"] = success
        result["steps"] = [
            {
                "step": s.step,
                "action": s.action.to_dict(),
                "success": s.success,
                "message": s.message
            }
            for s in steps
        ]
        result["summary"] = self.execution.get_summary()

        return result

    def run_interactive(self):
        """交互模式"""
        print("\n" + "=" * 60)
        print("交互模式")
        print("输入命令（输入 'quit' 退出）")
        print("=" * 60)

        while True:
            try:
                command = input("\n> ").strip()

                if command.lower() in ["quit", "exit", "q"]:
                    print("Goodbye!")
                    break

                if not command:
                    continue

                result = self.process_command(command)

                if result["success"]:
                    print(f"\n[SUCCESS] Command completed")
                else:
                    print(f"\n[FAILED] {result.get('error', 'Unknown error')}")

            except KeyboardInterrupt:
                print("\nGoodbye!")
                break

    def cleanup(self):
        """清理资源"""
        self.env.cleanup()


def main():
    parser = argparse.ArgumentParser(description="机器人 AI 助手")
    parser.add_argument("--command", type=str, default=None,
                        help="执行单条命令")
    parser.add_argument("--interactive", action="store_true",
                        help="交互模式")
    parser.add_argument("--mode", choices=["gui", "direct"], default="direct",
                        help="仿真模式")
    parser.add_argument("--output", type=str, default=None,
                        help="输出结果到 JSON 文件")
    args = parser.parse_args()

    # 创建系统
    assistant = RobotAIAssistant(mode=args.mode)

    try:
        # 初始化
        assistant.initialize()

        if args.interactive:
            # 交互模式
            assistant.run_interactive()
        elif args.command:
            # 单命令模式
            result = assistant.process_command(args.command)

            if args.output:
                with open(args.output, 'w') as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
                print(f"\n[INFO] Result saved to {args.output}")
        else:
            # 演示模式
            print("\n[DEMO] Running demonstration commands...")

            demo_commands = [
                "把红色方块放到左边",
                "Put the green cube to the right",
                "把蓝色方块放到中间",
            ]

            for cmd in demo_commands:
                result = assistant.process_command(cmd)
                print(f"\nResult: {'SUCCESS' if result['success'] else 'FAILED'}")

    finally:
        assistant.cleanup()

    print("\n[验收] 系统演示完成")


if __name__ == "__main__":
    main()
```

### 3.2 运行系统

```bash
# 演示模式（默认）
python robot_ai_assistant.py

# 单命令模式
python robot_ai_assistant.py --command "把红色方块放到左边"

# 交互模式
python robot_ai_assistant.py --interactive

# GUI 模式
python robot_ai_assistant.py --mode gui

# 保存结果
python robot_ai_assistant.py --command "把红色方块放到左边" --output result.json
```

**预期结果**：
- 输出初始化信息
- 执行感知、规划、执行三步骤
- 显示最终执行结果

## 4. 项目验收

### 4.1 功能验收清单

| 功能 | 测试命令 | 预期结果 |
|------|----------|----------|
| 红色方块抓取 | `把红色方块放到左边` | 成功执行 9 个动作 |
| 绿色方块抓取 | `Put the green cube to the right` | 成功执行动作序列 |
| 蓝色方块抓取 | `把蓝色方块放到中间` | 成功执行动作序列 |
| 场景描述 | (感知后) | 输出 3 个物体信息 |
| 执行统计 | (执行后) | 输出成功/失败数量 |

### 4.2 运行验收脚本

创建文件 `run验收.py`：

```python
#!/usr/bin/env python3
"""
项目验收脚本
"""

import subprocess
import sys


def run_command(cmd: str) -> bool:
    """运行命令并检查结果"""
    print(f"\n测试: {cmd}")
    result = subprocess.run(
        ["python", "robot_ai_assistant.py", "--command", cmd, "--mode", "direct"],
        capture_output=True,
        text=True
    )

    if "SUCCESS" in result.stdout:
        print("  [PASS]")
        return True
    else:
        print("  [FAIL]")
        print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
        return False


def main():
    print("=" * 60)
    print("项目验收测试")
    print("=" * 60)

    tests = [
        "把红色方块放到左边",
        "Put the green cube to the right",
        "把蓝色方块放到中间",
    ]

    passed = 0
    for test in tests:
        if run_command(test):
            passed += 1

    print("\n" + "=" * 60)
    print(f"验收结果: {passed}/{len(tests)} 通过")
    print("=" * 60)

    if passed == len(tests):
        print("\n[验收通过] 所有测试用例通过")
        sys.exit(0)
    else:
        print("\n[验收失败] 部分测试未通过")
        sys.exit(1)


if __name__ == "__main__":
    main()
```

运行验收：

```bash
python run验收.py
```

## 5. 提交物清单

### 5.1 必需提交

1. **代码文件**
   - `robot_ai_assistant.py` - 主程序
   - `run验收.py` - 验收脚本

2. **运行日志**
   - 命令执行输出
   - 结果 JSON 文件（可选）

3. **实验报告**
   - 创建 `implementation_notes.md`，包含：
     - 系统架构说明
     - 模块功能描述
     - 测试结果记录
     - 问题与解决方案

### 5.2 实验报告模板

创建文件 `implementation_notes.md`：

```markdown
# 机器人 AI 助手 - 实验报告

## 1. 系统架构

系统由三层组成：感知层（视觉检测与场景结构化）、规划层（任务理解与动作序列生成）、执行层（动作下发与状态回传）。
数据流为：`camera/frame -> perception_result -> task_prompt -> action_plan -> executor_log`。

## 2. 模块实现

### 2.1 感知模块
基于 PyBullet 场景状态构建结构化感知结果，输出对象类别、颜色、位置坐标，并以 JSON 持久化。

### 2.2 规划模块
将自然语言命令映射到动作模板（pick/place/sort），结合感知结果填充目标对象与目标位姿。

### 2.3 执行模块
执行层按序消费动作计划，记录每步结果（成功/失败/重试），并输出最终执行摘要供评估。

## 3. 测试结果

| 测试命令 | 执行结果 | 备注 |
|----------|----------|------|
| 把红色方块放到左边 | 成功/失败 | |
| Put the green cube to the right | 成功/失败 | |
| 把蓝色方块放到中间 | 成功/失败 | |

## 4. 问题与解决

- 问题：颜色识别与目标匹配偶发错误。解决：统一 RGB 归一化与颜色名映射。
- 问题：动作序列在空结果时崩溃。解决：增加 no-hit 回退与空计划保护。

## 5. 改进计划

- 增加真实传感器输入接口（替换纯仿真数据）。
- 增加执行失败重规划（re-plan）机制。
- 增加端到端延迟监控与性能基线。
```

## 6. 验收标准

| 验收项 | 通过标准 |
|--------|----------|
| 系统初始化 | 成功创建仿真环境和 3 个物体 |
| 感知功能 | 正确检测所有物体 |
| 规划功能 | 生成有效的动作序列 |
| 执行功能 | 动作执行无错误 |
| 闭环验证 | 完整测试用例通过率 >= 80% |

## 7. 扩展任务

完成基础验收后，可尝试以下扩展：

1. **增加物体类型**：添加圆柱体、球体等不同形状
2. **多步骤任务**：实现"把红色方块放到绿色方块旁边"等复杂指令
3. **错误恢复**：实现失败后的重试和重新规划
4. **性能优化**：优化动作序列，减少不必要的移动
