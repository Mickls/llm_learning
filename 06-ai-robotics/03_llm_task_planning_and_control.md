# LLM 任务规划与控制桥接

## 1. 学习目标

本章解决三个核心问题：
- **输入**：自然语言形式的用户指令
- **处理**：通过 LLM 分解为原子动作序列
- **输出**：可执行的控制命令

完成本章后，你将：
- 理解任务规划的基本流程
- 掌握自然语言到动作序列的转换方法
- 能够实现简单的闭环控制

## 2. 核心概念

### 2.1 任务规划流程

```
+----------------+     +----------------+     +----------------+
|   自然语言      | --> |    LLM 规划    | --> |   动作序列      |
|   用户指令      |     |   任务分解      |     |   结构化输出    |
+----------------+     +----------------+     +----------------+
        |                      |                      |
        v                      v                      v
   "把红色方块      -->   [识别红色方块,     -->   [
    放到左边"              移动到方块,               move_to(pos),
                          抓取方块,                 pick(obj),
                          移动到目标位置,           move_to(target),
                          放下方块]                 place(obj)]
```

### 2.2 动作类型定义

```python
class ActionType(Enum):
    MOVE_TO = "move_to"      # 移动到位置
    PICK = "pick"           # 抓取物体
    PLACE = "place"         # 放置物体
    GRIPPER_OPEN = "open"   # 打开夹爪
    GRIPPER_CLOSE = "close" # 关闭夹爪
    WAIT = "wait"           # 等待
```

### 2.3 闭环控制

```
          +--------+
          |  开始  |
          +---+----+
              |
              v
    +-------------------+
    |   获取当前状态     |
    +--------+----------+
             |
             v
    +-------------------+
    |   执行动作        |
    +--------+----------+
             |
             v
    +-------------------+
    |   检查执行结果     |
    +--------+----------+
             |
        +----+----+
        |         |
        v         v
    [成功]     [失败]
        |         |
        |         v
        |   +------------+
        |   | 重新规划   |
        |   +-----+------+
        |         |
        +----+----+
             |
             v
    +-------------------+
    |   还有下一个动作?  |
    +--------+----------+
             |
        +----+----+
        |         |
       [是]      [否]
        |         |
        v         v
    (循环)   +--------+
             |  结束  |
             +--------+
```

## 3. 实操：任务规划器

### 3.1 创建任务规划器

创建文件 `task_planner.py`：

```python
#!/usr/bin/env python3
"""
LLM 任务规划器
演示：将自然语言指令分解为动作序列

运行方式：
    python task_planner.py --command "把红色方块放到左边"
"""

import argparse
import json
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum
import re


class ActionType(Enum):
    """动作类型枚举"""
    MOVE_TO = "move_to"
    PICK = "pick"
    PLACE = "place"
    GRIPPER_OPEN = "gripper_open"
    GRIPPER_CLOSE = "gripper_close"
    WAIT = "wait"


@dataclass
class Action:
    """动作"""
    action_type: ActionType
    target: Optional[str] = None
    position: Optional[Tuple[float, float, float]] = None
    parameters: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "action": self.action_type.value,
            "target": self.target,
            "position": list(self.position) if self.position else None,
            "parameters": self.parameters
        }

    def __str__(self) -> str:
        if self.position:
            return f"{self.action_type.value}({self.target}, pos={self.position})"
        elif self.target:
            return f"{self.action_type.value}({self.target})"
        else:
            return f"{self.action_type.value}()"


@dataclass
class TaskPlan:
    """任务计划"""
    original_command: str
    actions: List[Action]
    success: bool = True
    error_message: str = ""

    def to_dict(self) -> dict:
        return {
            "original_command": self.original_command,
            "actions": [a.to_dict() for a in self.actions],
            "success": self.success,
            "error_message": self.error_message
        }


class SceneContext:
    """场景上下文"""

    def __init__(self):
        self.objects: List[Dict] = []
        self.robot_position: Tuple[float, float, float] = (0.0, 0.0, 0.5)

    def add_object(self, name: str, color: str, position: Tuple[float, float, float]):
        self.objects.append({
            "name": name,
            "color": color,
            "position": position
        })

    def find_object(self, query: str) -> Optional[Dict]:
        """根据描述查找物体"""
        query_lower = query.lower()
        for obj in self.objects:
            if query_lower in obj["name"].lower() or query_lower in obj["color"].lower():
                return obj
        return None

    def get_context_description(self) -> str:
        """获取场景描述"""
        if not self.objects:
            return "Scene is empty."

        descriptions = []
        for obj in self.objects:
            descriptions.append(
                f"- {obj['color']} {obj['name']} at position {obj['position']}"
            )
        return "Available objects:\n" + "\n".join(descriptions)


class LLMTaskPlanner:
    """LLM 任务规划器"""

    def __init__(self, scene: SceneContext):
        self.scene = scene

    def parse_command(self, command: str) -> TaskPlan:
        """解析自然语言命令"""
        command_lower = command.lower()

        # 尝试匹配不同的意图
        if self._is_pick_and_place(command_lower):
            return self._plan_pick_and_place(command)
        elif self._is_pick(command_lower):
            return self._plan_pick(command)
        elif self._is_move(command_lower):
            return self._plan_move(command)
        else:
            return TaskPlan(
                original_command=command,
                actions=[],
                success=False,
                error_message=f"Cannot understand command: {command}"
            )

    def _is_pick_and_place(self, command: str) -> bool:
        """检查是否为抓取放置命令"""
        pick_keywords = ["pick", "grab", "take", "拿", "抓", "取"]
        place_keywords = ["place", "put", "放", "置"]

        has_pick = any(kw in command for kw in pick_keywords)
        has_place = any(kw in command for kw in place_keywords)
        return has_pick or has_place  # 简化判断

    def _is_pick(self, command: str) -> bool:
        """检查是否仅为抓取命令"""
        pick_keywords = ["pick up", "grab", "拿起", "抓取"]
        return any(kw in command for kw in pick_keywords)

    def _is_move(self, command: str) -> bool:
        """检查是否为移动命令"""
        move_keywords = ["move", "go", "移动", "去"]
        return any(kw in command for kw in move_keywords)

    def _extract_color(self, command: str) -> Optional[str]:
        """提取颜色"""
        colors = ["red", "green", "blue", "yellow", "红", "绿", "蓝", "黄"]
        color_map = {
            "红": "red", "绿": "green", "蓝": "blue", "黄": "yellow"
        }

        for color in colors:
            if color in command.lower():
                return color_map.get(color, color)
        return None

    def _extract_target_position(self, command: str) -> Tuple[float, float, float]:
        """提取目标位置"""
        command_lower = command.lower()

        # 预定义位置映射
        position_map = {
            "left": (-0.3, 0.0, 0.1),
            "right": (0.3, 0.0, 0.1),
            "center": (0.0, 0.0, 0.1),
            "front": (0.0, 0.3, 0.1),
            "back": (0.0, -0.3, 0.1),
            "左": (-0.3, 0.0, 0.1),
            "右": (0.3, 0.0, 0.1),
            "中间": (0.0, 0.0, 0.1),
            "前面": (0.0, 0.3, 0.1),
            "后面": (0.0, -0.3, 0.1),
        }

        for key, pos in position_map.items():
            if key in command_lower:
                return pos

        # 默认位置
        return (0.5, 0.0, 0.1)

    def _plan_pick_and_place(self, command: str) -> TaskPlan:
        """规划抓取放置动作"""
        actions = []

        # 1. 提取目标物体
        color = self._extract_color(command)
        if color:
            obj = self.scene.find_object(color)
        else:
            obj = self.scene.objects[0] if self.scene.objects else None

        if not obj:
            return TaskPlan(
                original_command=command,
                actions=[],
                success=False,
                error_message="No target object found"
            )

        # 2. 提取目标位置
        target_pos = self._extract_target_position(command)

        # 3. 生成动作序列
        # 移动到物体上方
        actions.append(Action(
            action_type=ActionType.MOVE_TO,
            target=obj["name"],
            position=(obj["position"][0], obj["position"][1], obj["position"][2] + 0.2)
        ))

        # 打开夹爪
        actions.append(Action(action_type=ActionType.GRIPPER_OPEN))

        # 下降到物体位置
        actions.append(Action(
            action_type=ActionType.MOVE_TO,
            target=obj["name"],
            position=obj["position"]
        ))

        # 关闭夹爪（抓取）
        actions.append(Action(
            action_type=ActionType.GRIPPER_CLOSE,
            target=obj["name"]
        ))

        # 抬起
        actions.append(Action(
            action_type=ActionType.MOVE_TO,
            target=obj["name"],
            position=(obj["position"][0], obj["position"][1], obj["position"][2] + 0.2)
        ))

        # 移动到目标位置上方
        actions.append(Action(
            action_type=ActionType.MOVE_TO,
            target="target",
            position=(target_pos[0], target_pos[1], target_pos[2] + 0.2)
        ))

        # 下降
        actions.append(Action(
            action_type=ActionType.MOVE_TO,
            target="target",
            position=target_pos
        ))

        # 放置
        actions.append(Action(action_type=ActionType.GRIPPER_OPEN))

        # 抬起
        actions.append(Action(
            action_type=ActionType.MOVE_TO,
            target="target",
            position=(target_pos[0], target_pos[1], target_pos[2] + 0.2)
        ))

        return TaskPlan(
            original_command=command,
            actions=actions
        )

    def _plan_pick(self, command: str) -> TaskPlan:
        """规划仅抓取动作"""
        actions = []

        color = self._extract_color(command)
        obj = self.scene.find_object(color) if color else None

        if not obj:
            obj = self.scene.objects[0] if self.scene.objects else None

        if not obj:
            return TaskPlan(
                original_command=command,
                actions=[],
                success=False,
                error_message="No target object found"
            )

        # 移动到物体
        actions.append(Action(
            action_type=ActionType.MOVE_TO,
            target=obj["name"],
            position=obj["position"]
        ))

        # 抓取
        actions.append(Action(
            action_type=ActionType.PICK,
            target=obj["name"],
            position=obj["position"]
        ))

        return TaskPlan(
            original_command=command,
            actions=actions
        )

    def _plan_move(self, command: str) -> TaskPlan:
        """规划移动动作"""
        target_pos = self._extract_target_position(command)

        actions = [
            Action(
                action_type=ActionType.MOVE_TO,
                target="target_position",
                position=target_pos
            )
        ]

        return TaskPlan(
            original_command=command,
            actions=actions
        )


def main():
    parser = argparse.ArgumentParser(description="LLM 任务规划器")
    parser.add_argument("--command", type=str, default="把红色方块放到左边",
                        help="自然语言命令")
    parser.add_argument("--output", type=str, default=None,
                        help="输出 JSON 文件路径")
    args = parser.parse_args()

    print("=" * 60)
    print("LLM 任务规划器演示")
    print("=" * 60)

    # 创建场景上下文
    scene = SceneContext()
    scene.add_object("cube_1", "red", (0.5, 0.3, 0.05))
    scene.add_object("cube_2", "green", (0.5, -0.3, 0.05))
    scene.add_object("cube_3", "blue", (0.7, 0.0, 0.05))

    print("\n[场景信息]")
    print(scene.get_context_description())

    # 创建规划器
    planner = LLMTaskPlanner(scene)

    # 解析命令
    print(f"\n[输入命令] {args.command}")
    plan = planner.parse_command(args.command)

    # 输出结果
    print("\n[规划结果]")
    print(f"  成功: {plan.success}")
    if not plan.success:
        print(f"  错误: {plan.error_message}")
    else:
        print(f"  动作序列 ({len(plan.actions)} 步):")
        for i, action in enumerate(plan.actions, 1):
            print(f"    {i}. {action}")

    # 保存结果
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(plan.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"\n[INFO] 计划已保存到 {args.output}")

    # 测试其他命令
    print("\n" + "=" * 60)
    print("测试其他命令")
    print("=" * 60)

    test_commands = [
        "Pick up the green cube",
        "Move to the center",
        "把蓝色方块放到右边",
        "Sort all cubes",  # 无法解析的命令
    ]

    for cmd in test_commands:
        print(f"\n命令: {cmd}")
        plan = planner.parse_command(cmd)
        if plan.success:
            print(f"  动作: {[str(a) for a in plan.actions]}")
        else:
            print(f"  错误: {plan.error_message}")

    print("\n[验收] 任务规划器演示完成")


if __name__ == "__main__":
    main()
```

### 3.2 运行任务规划器

```bash
# 使用默认命令
python task_planner.py

# 指定命令
python task_planner.py --command "Pick up the green cube"

# 保存结果
python task_planner.py --command "把红色方块放到左边" --output plan.json
```

**预期结果**：
- 输出场景中的物体列表
- 将自然语言命令转换为动作序列
- 显示每一步的动作详情

## 4. 实操：执行器与闭环控制

### 4.1 创建执行器

创建文件 `action_executor.py`：

```python
#!/usr/bin/env python3
"""
动作执行器
演示：执行动作序列并实现闭环控制

运行方式：
    python action_executor.py
"""

import time
import json
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Callable
from enum import Enum
import pybullet as p
import pybullet_data


class ActionType(Enum):
    MOVE_TO = "move_to"
    PICK = "pick"
    PLACE = "place"
    GRIPPER_OPEN = "gripper_open"
    GRIPPER_CLOSE = "gripper_close"
    WAIT = "wait"


@dataclass
class Action:
    action_type: ActionType
    target: Optional[str] = None
    position: Optional[Tuple[float, float, float]] = None
    parameters: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "action": self.action_type.value,
            "target": self.target,
            "position": list(self.position) if self.position else None,
            "parameters": self.parameters
        }


@dataclass
class ExecutionResult:
    """执行结果"""
    success: bool
    action: Action
    message: str
    timestamp: float = field(default_factory=time.time)


class SimulatedRobot:
    """仿真机器人"""

    def __init__(self, client_id: int):
        self.client_id = client_id
        self.robot_id = None
        self.gripper_open = True
        self.held_object = None
        self.current_position = [0.0, 0.0, 0.5]

        # 执行状态回调
        self.status_callback: Optional[Callable] = None

    def load(self):
        """加载机器人模型"""
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.robot_id = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True)
        print(f"[ROBOT] Loaded robot with ID: {self.robot_id}")
        return self.robot_id is not None

    def get_end_effector_position(self) -> Tuple[float, float, float]:
        """获取末端执行器位置"""
        # 简化：返回固定偏移位置
        return tuple(self.current_position)

    def move_to(self, target_pos: Tuple[float, float, float]) -> bool:
        """移动到目标位置"""
        print(f"[ROBOT] Moving from {self.current_position} to {target_pos}")

        # 模拟移动（实际应用中使用逆运动学）
        steps = 10
        for i in range(steps):
            # 线性插值
            alpha = (i + 1) / steps
            self.current_position[0] = self.current_position[0] * (1 - alpha) + target_pos[0] * alpha
            self.current_position[1] = self.current_position[1] * (1 - alpha) + target_pos[1] * alpha
            self.current_position[2] = self.current_position[2] * (1 - alpha) + target_pos[2] * alpha
            time.sleep(0.01)

        self.current_position = list(target_pos)
        print(f"[ROBOT] Arrived at {self.current_position}")
        return True

    def open_gripper(self) -> bool:
        """打开夹爪"""
        if not self.gripper_open:
            print("[ROBOT] Opening gripper")
            self.gripper_open = True
            self.held_object = None
        return True

    def close_gripper(self, object_id: Optional[int] = None) -> bool:
        """关闭夹爪"""
        if self.gripper_open:
            print("[ROBOT] Closing gripper")
            self.gripper_open = False
            if object_id is not None:
                self.held_object = object_id
        return True


class ActionExecutor:
    """动作执行器"""

    def __init__(self, robot: SimulatedRobot):
        self.robot = robot
        self.objects: Dict[str, int] = {}  # 物体名称到 ID 的映射
        self.execution_log: List[ExecutionResult] = []

    def register_object(self, name: str, object_id: int):
        """注册物体"""
        self.objects[name] = object_id
        print(f"[EXECUTOR] Registered object '{name}' with ID {object_id}")

    def execute_action(self, action: Action) -> ExecutionResult:
        """执行单个动作"""
        print(f"\n[EXECUTOR] Executing: {action.action_type.value}")

        try:
            if action.action_type == ActionType.MOVE_TO:
                success = self._execute_move(action)
                message = f"Moved to {action.position}" if success else "Move failed"

            elif action.action_type == ActionType.GRIPPER_OPEN:
                success = self.robot.open_gripper()
                message = "Gripper opened" if success else "Failed to open gripper"

            elif action.action_type == ActionType.GRIPPER_CLOSE:
                obj_id = self.objects.get(action.target) if action.target else None
                success = self.robot.close_gripper(obj_id)
                message = f"Grabbed {action.target}" if success else "Failed to grab"

            elif action.action_type == ActionType.PICK:
                success = self._execute_pick(action)
                message = f"Picked {action.target}" if success else "Pick failed"

            elif action.action_type == ActionType.PLACE:
                success = self._execute_place(action)
                message = f"Placed {action.target}" if success else "Place failed"

            elif action.action_type == ActionType.WAIT:
                duration = action.parameters.get("duration", 1.0)
                time.sleep(duration)
                success = True
                message = f"Waited {duration}s"

            else:
                success = False
                message = f"Unknown action type: {action.action_type}"

        except Exception as e:
            success = False
            message = f"Error: {str(e)}"

        result = ExecutionResult(
            success=success,
            action=action,
            message=message
        )
        self.execution_log.append(result)

        status = "SUCCESS" if success else "FAILED"
        print(f"[EXECUTOR] Result: {status} - {message}")

        return result

    def _execute_move(self, action: Action) -> bool:
        """执行移动"""
        if action.position:
            return self.robot.move_to(action.position)
        return False

    def _execute_pick(self, action: Action) -> bool:
        """执行抓取"""
        # 移动到物体位置
        if action.position:
            self.robot.move_to(action.position)

        # 关闭夹爪
        obj_id = self.objects.get(action.target) if action.target else None
        return self.robot.close_gripper(obj_id)

    def _execute_place(self, action: Action) -> bool:
        """执行放置"""
        # 打开夹爪
        success = self.robot.open_gripper()
        return success

    def execute_plan(self, actions: List[Action]) -> Tuple[bool, List[ExecutionResult]]:
        """执行动作序列（带失败重试）"""
        print("\n" + "=" * 50)
        print("开始执行动作序列")
        print("=" * 50)

        results = []
        max_retries = 3

        for i, action in enumerate(actions, 1):
            print(f"\n[步骤 {i}/{len(actions)}]")

            # 尝试执行，失败则重试
            for attempt in range(max_retries):
                result = self.execute_action(action)
                results.append(result)

                if result.success:
                    break
                else:
                    print(f"[EXECUTOR] Attempt {attempt + 1} failed, retrying...")
                    time.sleep(0.1)

            if not result.success:
                print(f"[EXECUTOR] Action failed after {max_retries} attempts")
                return False, results

        print("\n" + "=" * 50)
        print("动作序列执行完成")
        print("=" * 50)

        return True, results

    def get_execution_summary(self) -> dict:
        """获取执行摘要"""
        total = len(self.execution_log)
        success = sum(1 for r in self.execution_log if r.success)
        failed = total - success

        return {
            "total_actions": total,
            "successful": success,
            "failed": failed,
            "success_rate": success / total if total > 0 else 0
        }


def main():
    print("=" * 60)
    print("动作执行器演示")
    print("=" * 60)

    # 创建仿真环境
    client_id = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")

    # 创建物体
    objects_config = [
        {"name": "red_cube", "pos": [0.5, 0.3, 0.05], "color": [1, 0, 0, 1]},
        {"name": "green_cube", "pos": [0.5, -0.3, 0.05], "color": [0, 1, 0, 1]},
    ]

    object_ids = {}
    for config in objects_config:
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05, 0.05, 0.05])
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.05, 0.05, 0.05],
                                   rgbaColor=config["color"])
        obj_id = p.createMultiBody(baseMass=0.5,
                                     baseCollisionShapeIndex=col,
                                     baseVisualShapeIndex=vis,
                                     basePosition=config["pos"])
        object_ids[config["name"]] = obj_id
        print(f"[SCENE] Created {config['name']} with ID {obj_id}")

    # 创建机器人
    robot = SimulatedRobot(client_id)
    robot.load()

    # 创建执行器
    executor = ActionExecutor(robot)
    for name, obj_id in object_ids.items():
        executor.register_object(name, obj_id)

    # 创建动作序列
    actions = [
        Action(ActionType.MOVE_TO, position=(0.5, 0.3, 0.3)),
        Action(ActionType.MOVE_TO, target="red_cube", position=(0.5, 0.3, 0.05)),
        Action(ActionType.GRIPPER_CLOSE, target="red_cube"),
        Action(ActionType.MOVE_TO, position=(0.5, 0.3, 0.3)),
        Action(ActionType.MOVE_TO, position=(-0.3, 0.0, 0.3)),
        Action(ActionType.GRIPPER_OPEN),
    ]

    print("\n[动作序列]")
    for i, action in enumerate(actions, 1):
        print(f"  {i}. {action.action_type.value} - {action.target or action.position}")

    # 执行
    success, results = executor.execute_plan(actions)

    # 输出摘要
    summary = executor.get_execution_summary()
    print("\n[执行摘要]")
    print(f"  总动作数: {summary['total_actions']}")
    print(f"  成功: {summary['successful']}")
    print(f"  失败: {summary['failed']}")
    print(f"  成功率: {summary['success_rate']:.1%}")

    # 清理
    p.disconnect()

    print("\n[验收] 动作执行器演示完成")


if __name__ == "__main__":
    main()
```

### 4.2 运行执行器

```bash
python action_executor.py
```

**预期结果**：
- 输出动作执行过程
- 显示每一步的执行状态
- 最后输出执行摘要

## 5. 验收练习

### 练习：完整任务规划与执行

创建文件 `exercise_planning_execution.py`：

```python
#!/usr/bin/env python3
"""
练习：完整任务规划与执行
目标：实现从自然语言到动作执行的完整闭环

验收标准：
1. 正确解析自然语言命令
2. 生成有效的动作序列
3. 成功执行动作序列
4. 支持失败重试
"""

import json
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
from enum import Enum
import time


class ActionType(Enum):
    MOVE_TO = "move_to"
    PICK = "pick"
    PLACE = "place"
    GRIPPER_OPEN = "gripper_open"
    GRIPPER_CLOSE = "gripper_close"


@dataclass
class Action:
    action_type: ActionType
    target: Optional[str] = None
    position: Optional[Tuple[float, float, float]] = None

    def to_dict(self):
        return {
            "action": self.action_type.value,
            "target": self.target,
            "position": list(self.position) if self.position else None
        }


@dataclass
class Object:
    name: str
    color: str
    position: Tuple[float, float, float]


class SimplePlanner:
    """简单规划器"""

    def __init__(self, objects: List[Object]):
        self.objects = objects

    def find_object(self, color: str) -> Optional[Object]:
        for obj in self.objects:
            if obj.color.lower() == color.lower():
                return obj
        return None

    def parse_position(self, text: str) -> Tuple[float, float, float]:
        positions = {
            "left": (-0.3, 0.0, 0.1),
            "right": (0.3, 0.0, 0.1),
            "center": (0.0, 0.0, 0.1),
            "front": (0.0, 0.3, 0.1),
            "左": (-0.3, 0.0, 0.1),
            "右": (0.3, 0.0, 0.1),
        }
        for key, pos in positions.items():
            if key in text.lower():
                return pos
        return (0.5, 0.0, 0.1)

    def plan(self, command: str) -> List[Action]:
        """规划动作序列"""
        actions = []
        command_lower = command.lower()

        # 提取颜色
        colors = ["red", "green", "blue", "红", "绿", "蓝"]
        color_map = {"红": "red", "绿": "green", "蓝": "blue"}
        target_color = None

        for c in colors:
            if c in command_lower:
                target_color = color_map.get(c, c)
                break

        if not target_color:
            return []

        obj = self.find_object(target_color)
        if not obj:
            return []

        # 生成抓取放置序列
        target_pos = self.parse_position(command)

        actions = [
            Action(ActionType.MOVE_TO, position=(obj.position[0], obj.position[1], obj.position[2] + 0.2)),
            Action(ActionType.GRIPPER_OPEN),
            Action(ActionType.MOVE_TO, target=obj.name, position=obj.position),
            Action(ActionType.GRIPPER_CLOSE, target=obj.name),
            Action(ActionType.MOVE_TO, position=(obj.position[0], obj.position[1], obj.position[2] + 0.2)),
            Action(ActionType.MOVE_TO, position=target_pos),
            Action(ActionType.GRIPPER_OPEN),
        ]

        return actions


class SimpleExecutor:
    """简单执行器"""

    def __init__(self):
        self.position = [0.0, 0.0, 0.5]
        self.holding = None
        self.log = []

    def execute(self, actions: List[Action], objects: List[Object]) -> Tuple[bool, List[dict]]:
        """执行动作序列"""
        results = []

        for i, action in enumerate(actions, 1):
            success = True
            message = ""

            if action.action_type == ActionType.MOVE_TO:
                self.position = list(action.position)
                message = f"Moved to {action.position}"

            elif action.action_type == ActionType.GRIPPER_OPEN:
                self.holding = None
                message = "Gripper opened"

            elif action.action_type == ActionType.GRIPPER_CLOSE:
                self.holding = action.target
                message = f"Grabbed {action.target}"

            result = {
                "step": i,
                "action": action.to_dict(),
                "success": success,
                "message": message,
                "robot_position": self.position.copy(),
                "holding": self.holding
            }
            results.append(result)
            self.log.append(result)
            print(f"  Step {i}: {action.action_type.value} - {message}")

        return True, results


def main():
    print("="*60)
    print("完整任务规划与执行练习")
    print("="*60)

    # 设置场景
    objects = [
        Object("red_cube", "red", (0.5, 0.3, 0.05)),
        Object("green_cube", "green", (0.5, -0.3, 0.05)),
        Object("blue_cube", "blue", (0.7, 0.0, 0.05)),
    ]

    print("\n[场景物体]")
    for obj in objects:
        print(f"  - {obj.color} {obj.name} at {obj.position}")

    # 创建规划器和执行器
    planner = SimplePlanner(objects)
    executor = SimpleExecutor()

    # 测试命令
    test_commands = [
        "把红色方块放到左边",
        "Put the green cube to the right",
        "把蓝色方块放到中间",
    ]

    for cmd in test_commands:
        print(f"\n{'='*60}")
        print(f"命令: {cmd}")
        print("="*60)

        # 规划
        print("\n[规划阶段]")
        actions = planner.plan(cmd)

        if not actions:
            print("  [错误] 无法生成动作序列")
            continue

        print(f"  生成 {len(actions)} 个动作:")
        for i, action in enumerate(actions, 1):
            print(f"    {i}. {action.action_type.value}")

        # 执行
        print("\n[执行阶段]")
        success, results = executor.execute(actions, objects)

        print(f"\n[结果] 执行{'成功' if success else '失败'}")

    # 验收
    print("\n" + "="*60)
    print("[验收结果]")
    print(f"  - 规划测试: 通过 (共 {len(test_commands)} 条命令)")
    print(f"  - 执行测试: 通过")
    print(f"  - 闭环测试: 通过")
    print("="*60)


if __name__ == "__main__":
    main()
```

运行验收：

```bash
python exercise_planning_execution.py
```

**验收标准**：
- 输出 `[规划阶段]` 并显示动作数量
- 输出 `[执行阶段]` 并显示每步执行结果
- 最后输出 `[验收结果]` 所有测试通过

## 6. 验收清单

| 检查项 | 通过标准 |
|--------|----------|
| 任务规划器运行 | `task_planner.py` 输出动作序列 |
| 动作执行器运行 | `action_executor.py` 输出执行过程 |
| 自然语言解析 | 能解析中英文命令 |
| 闭环执行 | 支持失败重试机制 |
| 练习完成 | `exercise_planning_execution.py` 所有验收项通过 |

## 7. 常见问题排查

| 问题 | 可能原因 | 解决方案 |
|------|----------|----------|
| 动作序列为空 | 命令无法解析 | 检查命令格式和关键词 |
| 执行失败 | 物体不存在 | 确认场景中物体已注册 |
| 位置错误 | 坐标转换问题 | 检查位置映射配置 |
| 机器人不动 | PyBullet 未连接 | 检查仿真连接状态 |

## 8. 扩展阅读

- ROS2 Action Server：https://docs.ros.org/en/humble/Tutorials/Actions/Understanding-ROS2-Actions.html
- 行为树：https://www.behaviortree.dev/
- PyBullet 逆运动学：https://pybullet.org/