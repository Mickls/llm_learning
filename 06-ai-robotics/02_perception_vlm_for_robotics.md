# 感知与 VLM 在机器人中的应用

## 1. 学习目标

本章解决三个核心问题：
- **输入**：机器人视觉传感器获取的原始图像
- **处理**：通过目标检测、语义理解转换为结构化信息
- **输出**：可供规划模块使用的任务级描述

完成本章后，你将：
- 理解机器人感知管道的基本流程
- 掌握目标检测结果的格式化输出
- 能够将视觉信息转换为任务提示

## 2. 核心概念

### 2.1 感知管道流程

```
+----------------+     +----------------+     +----------------+
|   图像获取      | --> |   目标检测      | --> |   语义理解      |
| (摄像头/仿真)   |     | (物体+位置)     |     | (场景描述)      |
+----------------+     +----------------+     +----------------+
                                                    |
                                                    v
                                            +----------------+
                                            |   任务提示      |
                                            | (结构化输出)    |
                                            +----------------+
```

### 2.2 目标检测输出格式

```python
detection_result = {
    "objects": [
        {
            "label": "red_cube",
            "confidence": 0.95,
            "bbox": [x_min, y_min, x_max, y_max],  # 像素坐标
            "center_3d": [x, y, z]  # 世界坐标（可选）
        }
    ],
    "timestamp": 1709123456.789,
    "frame_id": "camera_rgb"
}
```

### 2.3 VLM (Vision Language Model) 应用场景

| 场景 | 输入 | 输出 |
|------|------|------|
| 物体识别 | 图像 | 物体类别列表 |
| 场景理解 | 图像 + 问题 | 自然语言回答 |
| 任务提取 | 图像 + 指令 | 动作序列 |

## 3. 实操：视觉感知管道

### 3.1 创建仿真视觉系统

使用脚本 `ch02_perception_vlm.py`（本章统一交付文件）：

```python
#!/usr/bin/env python3
"""
视觉感知管道示例
演示：从仿真环境获取图像 -> 目标检测 -> 结构化输出

运行方式：
    python ch02_perception_vlm.py
"""

import argparse
import numpy as np
import pybullet as p
import pybullet_data
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import json
import time


@dataclass
class DetectedObject:
    """检测到的物体"""
    label: str
    confidence: float
    bbox_2d: Tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max)
    position_3d: Tuple[float, float, float]
    color: str


@dataclass
class PerceptionResult:
    """感知结果"""
    objects: List[DetectedObject]
    timestamp: float
    frame_id: str
    scene_description: str

    def to_dict(self):
        return {
            "objects": [
                {
                    "label": obj.label,
                    "confidence": obj.confidence,
                    "bbox_2d": list(obj.bbox_2d),
                    "position_3d": list(obj.position_3d),
                    "color": obj.color
                }
                for obj in self.objects
            ],
            "timestamp": self.timestamp,
            "frame_id": self.frame_id,
            "scene_description": self.scene_description
        }


class SimulatedVisionPipeline:
    """仿真视觉管道"""

    def __init__(self, mode: str = "direct"):
        """初始化"""
        self.mode = mode
        self.client_id = None
        self.robot_id = None
        self.objects = []

        # 颜色映射
        self.color_map = {
            (1.0, 0.0, 0.0): "red",
            (0.0, 1.0, 0.0): "green",
            (0.0, 0.0, 1.0): "blue",
            (1.0, 1.0, 0.0): "yellow",
            (1.0, 0.5, 0.0): "orange",
            (0.5, 0.0, 0.5): "purple",
        }

    def setup_environment(self):
        """设置仿真环境"""
        # 连接物理引擎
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

        # 创建测试物体
        self._create_test_objects()

        print(f"[INFO] Environment setup complete, client_id={self.client_id}")

    def _create_test_objects(self):
        """创建测试物体"""
        objects_config = [
            {"pos": [0.5, 0.3, 0.05], "color": [1, 0, 0, 1], "label": "red_cube"},
            {"pos": [0.5, -0.3, 0.05], "color": [0, 1, 0, 1], "label": "green_cube"},
            {"pos": [0.7, 0.0, 0.05], "color": [0, 0, 1, 1], "label": "blue_cube"},
        ]

        for config in objects_config:
            col_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05, 0.05, 0.05])
            vis_shape = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[0.05, 0.05, 0.05],
                rgbaColor=config["color"]
            )
            obj_id = p.createMultiBody(
                baseMass=0.5,
                baseCollisionShapeIndex=col_shape,
                baseVisualShapeIndex=vis_shape,
                basePosition=config["pos"]
            )
            self.objects.append({
                "id": obj_id,
                "label": config["label"],
                "color": config["color"]
            })

        print(f"[INFO] Created {len(self.objects)} test objects")

    def detect_objects(self) -> List[DetectedObject]:
        """检测物体（模拟目标检测）"""
        detected = []

        for obj in self.objects:
            pos, orn = p.getBasePositionAndOrientation(obj["id"])

            # 模拟 2D 边界框（基于 3D 位置投影）
            # 简化处理：使用固定大小的边界框
            x, y, z = pos
            bbox_size = 50  # 像素
            center_x = int(320 + x * 200)  # 简单投影
            center_y = int(240 - y * 200)
            bbox = (
                center_x - bbox_size // 2,
                center_y - bbox_size // 2,
                center_x + bbox_size // 2,
                center_y + bbox_size // 2
            )

            # 获取颜色名称
            r, g, b, a = obj["color"]
            color_name = self.color_map.get((round(r), round(g), round(b)), "unknown")

            detected.append(DetectedObject(
                label=obj["label"],
                confidence=0.95,  # 模拟置信度
                bbox_2d=bbox,
                position_3d=(round(x, 3), round(y, 3), round(z, 3)),
                color=color_name
            ))

        return detected

    def generate_scene_description(self, objects: List[DetectedObject]) -> str:
        """生成场景描述"""
        if not objects:
            return "Scene is empty, no objects detected."

        descriptions = []
        for obj in objects:
            desc = f"a {obj.color} {obj.label.replace('_', ' ')} at position ({obj.position_3d[0]:.2f}, {obj.position_3d[1]:.2f}, {obj.position_3d[2]:.2f})"
            descriptions.append(desc)

        return f"Scene contains {len(objects)} objects: " + ", ".join(descriptions) + "."

    def perceive(self) -> PerceptionResult:
        """执行完整感知流程"""
        # 步骤 1: 物体检测
        objects = self.detect_objects()

        # 步骤 2: 场景描述生成
        scene_desc = self.generate_scene_description(objects)

        # 步骤 3: 组装结果
        result = PerceptionResult(
            objects=objects,
            timestamp=time.time(),
            frame_id="camera_rgb_optical_frame",
            scene_description=scene_desc
        )

        return result

    def cleanup(self):
        """清理资源"""
        if self.client_id is not None:
            p.disconnect()
            print("[INFO] Simulation disconnected")


def main():
    parser = argparse.ArgumentParser(description="视觉感知管道示例")
    parser.add_argument("--mode", choices=["gui", "direct"], default="direct",
                        help="仿真模式")
    parser.add_argument("--output", type=str, default=None,
                        help="输出 JSON 文件路径")
    args = parser.parse_args()

    print("=" * 60)
    print("视觉感知管道演示")
    print("=" * 60)

    # 创建管道
    pipeline = SimulatedVisionPipeline(mode=args.mode)

    # 设置环境
    pipeline.setup_environment()

    # 执行感知
    print("\n[STEP 1] Executing perception...")
    result = pipeline.perceive()

    # 输出结果
    print("\n[STEP 2] Detection Results:")
    print(f"  Frame ID: {result.frame_id}")
    print(f"  Timestamp: {result.timestamp:.3f}")
    print(f"  Objects detected: {len(result.objects)}")

    for i, obj in enumerate(result.objects, 1):
        print(f"\n  Object {i}:")
        print(f"    Label: {obj.label}")
        print(f"    Color: {obj.color}")
        print(f"    Confidence: {obj.confidence:.2f}")
        print(f"    2D BBox: {obj.bbox_2d}")
        print(f"    3D Position: {obj.position_3d}")

    print(f"\n[STEP 3] Scene Description:")
    print(f"  {result.scene_description}")

    # 保存结果
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result.to_dict(), f, indent=2)
        print(f"\n[INFO] Results saved to {args.output}")

    # 清理
    pipeline.cleanup()

    print("\n[验收] 感知管道演示完成")


if __name__ == "__main__":
    main()
```

### 3.2 运行感知管道

```bash
# 基本运行
python ch02_perception_vlm.py

# 保存结果到文件
python ch02_perception_vlm.py --output perception_result.json

# GUI 模式查看环境
python ch02_perception_vlm.py --mode gui
```

**预期结果**：
- 输出检测到的 3 个物体信息
- 生成场景描述
- 可选保存 JSON 结果

## 4. 实操：任务提示生成

### 4.1 将感知结果转换为任务提示

创建文件 `task_prompt_generator.py`：

```python
#!/usr/bin/env python3
"""
任务提示生成器
演示：将感知结果转换为 LLM 可理解的任务提示

运行方式：
    python task_prompt_generator.py
"""

import json
import os
from dataclasses import dataclass
from typing import List, Optional
from enum import Enum

from openai import OpenAI


class ActionType(Enum):
    PICK = "pick"
    PLACE = "place"
    MOVE = "move"
    OPEN = "open"
    CLOSE = "close"


@dataclass
class TaskAction:
    """任务动作"""
    action_type: ActionType
    target_object: str
    target_position: Optional[tuple] = None
    preconditions: List[str] = None

    def to_dict(self):
        return {
            "action": self.action_type.value,
            "target": self.target_object,
            "position": list(self.target_position) if self.target_position else None,
            "preconditions": self.preconditions or []
        }


class TaskPromptGenerator:
    """任务提示生成器"""

    def __init__(self):
        self.scene_context = None
        self.detected_objects = []

    def load_perception_result(self, perception_data: dict):
        """加载感知结果"""
        self.scene_context = perception_data.get("scene_description", "")
        self.detected_objects = perception_data.get("objects", [])
        print(f"[INFO] Loaded {len(self.detected_objects)} objects from perception")

    def generate_system_prompt(self) -> str:
        """生成系统提示"""
        return """You are a robot task planner. Given a scene description and a user command,
you need to generate a sequence of actions for the robot to execute.

Available actions:
- pick(object): Pick up an object
- place(object, position): Place an object at a position
- move(position): Move to a position

Output format: JSON array of actions with 'action', 'target', and 'position' fields."""

    def generate_scene_prompt(self) -> str:
        """生成场景提示"""
        if not self.detected_objects:
            return "Current scene: No objects detected."

        object_list = []
        for obj in self.detected_objects:
            obj_desc = f"- {obj['color']} {obj['label']} at position {obj['position_3d']}"
            object_list.append(obj_desc)

        return f"Current scene:\n" + "\n".join(object_list)

    def generate_task_prompt(self, user_command: str) -> str:
        """生成完整任务提示"""
        system_prompt = self.generate_system_prompt()
        scene_prompt = self.generate_scene_prompt()

        full_prompt = f"""{system_prompt}

{scene_prompt}

User command: {user_command}

Generate the action sequence:"""

        return full_prompt

    def call_real_llm(self, task_prompt: str, model: str = "gpt-4o-mini") -> str:
        """真实 LLM 调用（默认路径）"""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY 未设置，无法执行真实任务规划。")

        client = OpenAI(
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL"),
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a robot task planner. Output strict JSON array only."},
                {"role": "user", "content": task_prompt},
            ],
            temperature=0.0,
        )
        return resp.choices[0].message.content or "[]"

    def parse_plan_from_response(self, llm_response: str) -> List[TaskAction]:
        """解析 LLM 响应为动作序列（真实流程与应急流程共用）"""
        # 真实流程：解析真实 LLM 的 JSON 输出
        # 实际应用中需要解析 JSON 响应
        actions = []

        # 简单的规则匹配示例
        if "pick" in llm_response.lower() or "拿" in llm_response:
            for obj in self.detected_objects:
                if obj["color"] in llm_response.lower() or obj["label"] in llm_response.lower():
                    actions.append(TaskAction(
                        action_type=ActionType.PICK,
                        target_object=obj["label"],
                        target_position=obj["position_3d"]
                    ))
                    break

        if "place" in llm_response.lower() or "放" in llm_response:
            # 查找放置位置
            actions.append(TaskAction(
                action_type=ActionType.PLACE,
                target_object=actions[0].target_object if actions else "unknown",
                target_position=(0.6, 0.0, 0.1)  # 默认位置
            ))

        return actions

    def generate_emergency_mock_llm_response(self, user_command: str) -> str:
        """仅在真实 LLM 不可用时使用的应急 mock 响应"""
        # 应急 mock：保证流程可演示，但不能替代真实验证
        responses = {
            "pick": '''[
    {"action": "pick", "target": "red_cube", "position": [0.5, 0.3, 0.05]}
]''',
            "place": '''[
    {"action": "pick", "target": "red_cube", "position": [0.5, 0.3, 0.05]},
    {"action": "place", "target": "red_cube", "position": [0.6, 0.0, 0.1]}
]''',
            "default": '''[
    {"action": "move", "target": "workspace", "position": [0.5, 0.0, 0.5]}
]'''
        }

        if "pick" in user_command.lower() or "拿" in user_command:
            return responses["pick"]
        elif "place" in user_command.lower() or "放" in user_command:
            return responses["place"]
        else:
            return responses["default"]


def main():
    print("=" * 60)
    print("任务提示生成器演示")
    print("=" * 60)

    # 创建生成器
    generator = TaskPromptGenerator()

    # 加载感知结果（演示样例）
    sample_perception = {
        "scene_description": "Scene contains 3 objects: a red cube, a green cube, and a blue cube.",
        "objects": [
            {"label": "red_cube", "color": "red", "position_3d": [0.5, 0.3, 0.05]},
            {"label": "green_cube", "color": "green", "position_3d": [0.5, -0.3, 0.05]},
            {"label": "blue_cube", "color": "blue", "position_3d": [0.7, 0.0, 0.05]}
        ]
    }

    generator.load_perception_result(sample_perception)

    # 测试不同命令
    test_commands = [
        "Pick up the red cube",
        "Place the red cube to the center",
        "Move to the workspace"
    ]

    for i, command in enumerate(test_commands, 1):
        print(f"\n{'='*60}")
        print(f"Test {i}: {command}")
        print("="*60)

        # 生成任务提示
        task_prompt = generator.generate_task_prompt(command)
        print("\n[Generated Prompt]:")
        print(task_prompt)

        # 默认真实 LLM；仅阻塞时回退应急 mock
        try:
            llm_response = generator.call_real_llm(task_prompt)
            print("\n[Real LLM Response]:")
        except Exception as e:
            print(f"\n[WARN] real LLM failed, fallback to emergency mock: {e}")
            llm_response = generator.generate_emergency_mock_llm_response(command)
            print("\n[Emergency Mock LLM Response]:")
        print(llm_response)

        # 解析动作
        actions = generator.parse_plan_from_response(llm_response)
        print("\n[Parsed Actions]:")
        for action in actions:
            print(f"  - {action.to_dict()}")

    print("\n" + "="*60)
    print("[验收] 任务提示生成器演示完成")
    print("="*60)


if __name__ == "__main__":
    main()
```

### 4.2 运行任务提示生成器

```bash
python task_prompt_generator.py
```

**预期结果**：
- 输出不同命令对应的任务提示
- 在真实 LLM 可用时，输出真实动作规划响应；阻塞时可展示应急 mock 响应
- 解析并输出动作序列

## 5. 验收练习

### 练习：完整感知到任务转换

在 `ch02_perception_vlm.py` 中完成“感知到任务转换”练习：

```python
#!/usr/bin/env python3
"""
练习：完整感知到任务转换
目标：从仿真环境感知物体并生成任务提示

验收标准：
1. 成功加载仿真环境
2. 正确检测 3 个物体
3. 生成可执行的动作序列
"""

import pybullet as p
import pybullet_data
import json
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class DetectedObject:
    label: str
    color: str
    position: Tuple[float, float, float]


def setup_simulation():
    """设置仿真环境"""
    client_id = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")

    # 创建物体
    objects_config = [
        {"pos": [0.4, 0.2, 0.05], "color": [1, 0, 0, 1], "name": "red_block"},
        {"pos": [0.4, -0.2, 0.05], "color": [0, 1, 0, 1], "name": "green_block"},
        {"pos": [0.6, 0.0, 0.05], "color": [0, 0, 1, 1], "name": "blue_block"},
    ]

    object_ids = []
    for config in objects_config:
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.04, 0.04, 0.04])
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.04, 0.04, 0.04],
                                   rgbaColor=config["color"])
        obj_id = p.createMultiBody(baseMass=0.3,
                                     baseCollisionShapeIndex=col,
                                     baseVisualShapeIndex=vis,
                                     basePosition=config["pos"])
        object_ids.append((obj_id, config["name"], config["color"]))

    return client_id, object_ids


def detect_objects(object_ids) -> List[DetectedObject]:
    """检测物体"""
    detected = []
    color_names = {
        (1, 0, 0): "red",
        (0, 1, 0): "green",
        (0, 0, 1): "blue"
    }

    for obj_id, name, color in object_ids:
        pos, _ = p.getBasePositionAndOrientation(obj_id)
        r, g, b = int(color[0]), int(color[1]), int(color[2])
        color_name = color_names.get((r, g, b), "unknown")

        detected.append(DetectedObject(
            label=name,
            color=color_name,
            position=(round(pos[0], 3), round(pos[1], 3), round(pos[2], 3))
        ))

    return detected


def generate_action_sequence(detected: List[DetectedObject], command: str) -> List[dict]:
    """根据命令生成动作序列"""
    actions = []

    if "pick" in command.lower() or "拿" in command:
        # 找到目标物体
        target_color = None
        for color in ["red", "green", "blue"]:
            if color in command.lower():
                target_color = color
                break

        if target_color:
            for obj in detected:
                if obj.color == target_color:
                    actions.append({
                        "step": 1,
                        "action": "move_to",
                        "target": obj.label,
                        "position": list(obj.position)
                    })
                    actions.append({
                        "step": 2,
                        "action": "pick",
                        "target": obj.label
                    })
                    break

    elif "sort" in command.lower() or "排序" in command:
        # 按颜色排序
        sorted_objects = sorted(detected, key=lambda x: x.color)
        for i, obj in enumerate(sorted_objects):
            actions.append({
                "step": i + 1,
                "action": "pick_and_place",
                "target": obj.label,
                "from": list(obj.position),
                "to": [0.5, -0.2 + i * 0.2, 0.05]
            })

    return actions


def main():
    print("="*50)
    print("感知到任务转换练习")
    print("="*50)

    # 步骤 1: 设置环境
    print("\n[STEP 1] Setting up simulation...")
    client_id, object_ids = setup_simulation()
    print(f"[CHECK] Simulation created: client_id={client_id}")
    print(f"[CHECK] Objects created: {len(object_ids)}")

    # 步骤 2: 感知
    print("\n[STEP 2] Detecting objects...")
    detected = detect_objects(object_ids)
    print(f"[CHECK] Objects detected: {len(detected)}")
    for obj in detected:
        print(f"  - {obj.color} {obj.label} at {obj.position}")

    # 步骤 3: 生成动作序列
    print("\n[STEP 3] Generating action sequences...")
    test_commands = [
        "Pick the red block",
        "Sort blocks by color"
    ]

    for cmd in test_commands:
        print(f"\nCommand: {cmd}")
        actions = generate_action_sequence(detected, cmd)
        print(f"Actions: {json.dumps(actions, indent=2)}")

    # 清理
    p.disconnect()

    # 验收
    print("\n" + "="*50)
    print("[验收] 结果:")
    print(f"  - 环境设置: {'通过' if client_id is not None else '失败'}")
    print(f"  - 物体检测: {'通过' if len(detected) == 3 else '失败'}")
    print(f"  - 动作生成: {'通过' if len(actions) > 0 else '失败'}")
    print("="*50)


if __name__ == "__main__":
    main()
```

运行验收：

```bash
python ch02_perception_vlm.py
```

**验收标准**：
- 输出 `[CHECK] Objects detected: 3`
- 正确显示红、绿、蓝三个方块的位置
- 为不同命令生成正确的动作序列

## 6. 验收清单

| 检查项 | 通过标准 |
|--------|----------|
| 视觉管道运行 | `ch02_perception_vlm.py` 输出 3 个物体信息 |
| 场景描述生成 | 输出包含物体位置的结构化描述 |
| 任务提示生成 | 能将命令转换为 JSON 格式的动作序列 |
| 练习完成 | `ch02_perception_vlm.py` 所有验收项通过 |

## 7. 常见问题排查

| 问题 | 可能原因 | 解决方案 |
|------|----------|----------|
| PyBullet 连接失败 | 未安装依赖 | `pip install pybullet` |
| 物体位置错误 | 仿真未稳定 | 增加仿真步数 |
| JSON 解析错误 | 格式不正确 | 检查响应格式 |
| 颜色检测错误 | RGBA 归一化问题 | 使用 `(int(r), int(g), int(b))` |

## 8. 扩展阅读

- OpenCV 文档：https://docs.opencv.org/
- CLIP 模型：https://github.com/openai/CLIP
- YOLO 目标检测：https://github.com/ultralytics/ultralytics
