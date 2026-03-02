# ROS2 与机器人系统基础

## 1. 学习目标

本章解决三个核心问题：
- **输入**：机器人系统中的多个模块如何协同工作
- **处理**：通过标准化通信机制实现模块间数据交换
- **输出**：可扩展、可维护的机器人软件架构

完成本章后，你将：
- 理解 ROS2 三种通信机制的应用场景
- 掌握使用 PyBullet 仿真替代 ROS2 的方法
- 能够构建简单的发布-订阅系统

## 2. 核心概念

### 2.1 机器人系统分层

```
+------------------+
|     应用层       |  任务规划、人机交互
+------------------+
|     决策层       |  行为树、状态机
+------------------+
|     控制层       |  轨迹规划、运动控制
+------------------+
|     感知层       |  视觉、激光雷达、IMU
+------------------+
|     硬件层       |  传感器、执行器
+------------------+
```

### 2.2 ROS2 通信机制对比

| 通信方式 | 特点 | 典型场景 |
|----------|------|----------|
| **Topic** | 持续消息流，多对多 | 传感器数据、状态广播 |
| **Service** | 一次请求一次响应 | 参数配置、单次查询 |
| **Action** | 长任务 + 进度反馈 | 导航、抓取动作 |

### 2.3 PyBullet 仿真环境

PyBullet 是一个开源物理仿真库，可在无 ROS2 环境下模拟机器人行为：

```python
import pybullet as p
import pybullet_data

# 连接仿真器
physics_client = p.connect(p.GUI)  # 或 p.DIRECT 无 GUI 模式
p.setAdditionalSearchPath(pybullet_data.getDataPath())

# 加载地面和机器人
p.loadURDF("plane.urdf")
robot = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0])
```

## 3. 实操：仿真环境搭建

### 3.1 创建基础仿真脚本

创建文件 `sim_basics.py`：

```python
#!/usr/bin/env python3
"""
机器人仿真基础示例
演示：加载环境、创建简单物体、控制关节

运行方式：
    python sim_basics.py --mode gui      # 显示 GUI
    python sim_basics.py --mode direct   # 无 GUI 模式
"""

import argparse
import time
import pybullet as p
import pybullet_data


def create_simulation(mode: str = "gui"):
    """创建并运行基础仿真环境"""
    # 连接物理引擎
    if mode == "gui":
        client_id = p.connect(p.GUI)
        print(f"[INFO] GUI mode connected, client_id={client_id}")
    else:
        client_id = p.connect(p.DIRECT)
        print(f"[INFO] DIRECT mode connected, client_id={client_id}")

    # 设置资源路径
    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    # 配置重力
    p.setGravity(0, 0, -9.81)

    # 加载地面
    plane_id = p.loadURDF("plane.urdf")
    print(f"[INFO] Plane loaded, id={plane_id}")

    # 加载机械臂（KUKA IIWA）
    robot_id = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True)
    print(f"[INFO] Robot loaded, id={robot_id}")

    # 获取关节信息
    num_joints = p.getNumJoints(robot_id)
    print(f"[INFO] Robot has {num_joints} joints")

    joint_info = []
    for i in range(num_joints):
        info = p.getJointInfo(robot_id, i)
        joint_name = info[1].decode('utf-8')
        joint_type = info[2]
        joint_info.append({
            'index': i,
            'name': joint_name,
            'type': joint_type,
            'lower_limit': info[8],
            'upper_limit': info[9]
        })
        print(f"  Joint {i}: {joint_name} (type={joint_type})")

    return client_id, robot_id, joint_info


def step_simulation(steps: int = 1000):
    """执行仿真步进"""
    for i in range(steps):
        p.stepSimulation()
        if i % 100 == 0:
            print(f"[STEP] Simulation step {i}/{steps}")
    print(f"[INFO] Simulation completed {steps} steps")


def main():
    parser = argparse.ArgumentParser(description="机器人仿真基础示例")
    parser.add_argument("--mode", choices=["gui", "direct"], default="gui",
                        help="仿真模式: gui(显示窗口) 或 direct(无窗口)")
    parser.add_argument("--steps", type=int, default=1000,
                        help="仿真步数")
    args = parser.parse_args()

    print("=" * 50)
    print("机器人仿真基础示例")
    print("=" * 50)

    # 创建仿真
    client_id, robot_id, joint_info = create_simulation(args.mode)

    # 运行仿真
    step_simulation(args.steps)

    # 断开连接
    p.disconnect()
    print("[INFO] Simulation disconnected")


if __name__ == "__main__":
    main()
```

### 3.2 运行仿真

```bash
# GUI 模式（推荐首次运行）
python sim_basics.py --mode gui --steps 500

# 无 GUI 模式（适合服务器/CI）
python sim_basics.py --mode direct --steps 500
```

**预期结果**：
- 终端输出关节信息
- GUI 模式下显示 3D 仿真窗口
- 仿真步数执行完毕

## 4. 实操：发布-订阅模式模拟

### 4.1 创建消息通信模拟

创建文件 `pubsub_simulation.py`：

```python
#!/usr/bin/env python3
"""
发布-订阅模式模拟
演示：模拟 ROS2 Topic 通信机制

运行方式：
    python pubsub_simulation.py
"""

import time
import threading
import queue
from dataclasses import dataclass
from typing import Callable, List, Dict
import random


@dataclass
class SensorData:
    """模拟传感器数据消息"""
    timestamp: float
    data: float
    frame_id: str

    def __str__(self):
        return f"SensorData(t={self.timestamp:.2f}, data={self.data:.3f}, frame={self.frame_id})"


class Topic:
    """模拟 ROS2 Topic"""

    def __init__(self, name: str, msg_type: type):
        self.name = name
        self.msg_type = msg_type
        self.subscribers: List[Callable] = []
        self.message_count = 0

    def subscribe(self, callback: Callable):
        """订阅话题"""
        self.subscribers.append(callback)
        print(f"[TOPIC] {self.name}: New subscriber added (total: {len(self.subscribers)})")

    def publish(self, msg):
        """发布消息"""
        if not isinstance(msg, self.msg_type):
            print(f"[ERROR] Message type mismatch for topic {self.name}")
            return
        self.message_count += 1
        for callback in self.subscribers:
            callback(msg)

    def get_stats(self):
        return {
            'name': self.name,
            'subscribers': len(self.subscribers),
            'messages_published': self.message_count
        }


class Publisher:
    """发布者"""

    def __init__(self, topic: Topic):
        self.topic = topic

    def publish(self, msg):
        self.topic.publish(msg)
        print(f"[PUB] Published to {self.topic.name}: {msg}")


class Subscriber:
    """订阅者"""

    def __init__(self, topic: Topic, callback: Callable, name: str = "unnamed"):
        self.topic = topic
        self.name = name
        self.message_queue = queue.Queue()
        self.received_count = 0

        def wrapped_callback(msg):
            self.received_count += 1
            self.message_queue.put(msg)
            callback(msg)

        topic.subscribe(wrapped_callback)

    def get_stats(self):
        return {
            'name': self.name,
            'topic': self.topic.name,
            'received': self.received_count
        }


class SensorNode:
    """模拟传感器节点"""

    def __init__(self, topic: Topic, sensor_name: str, publish_rate: float = 10.0):
        self.topic = topic
        self.sensor_name = sensor_name
        self.publish_rate = publish_rate
        self.publisher = Publisher(topic)
        self.running = False
        self.thread = None

    def _publish_loop(self):
        """发布循环"""
        while self.running:
            msg = SensorData(
                timestamp=time.time(),
                data=random.uniform(0, 100),
                frame_id=self.sensor_name
            )
            self.publisher.publish(msg)
            time.sleep(1.0 / self.publish_rate)

    def start(self):
        """启动节点"""
        self.running = True
        self.thread = threading.Thread(target=self._publish_loop, daemon=True)
        self.thread.start()
        print(f"[NODE] SensorNode '{self.sensor_name}' started at {self.publish_rate}Hz")

    def stop(self):
        """停止节点"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        print(f"[NODE] SensorNode '{self.sensor_name}' stopped")


class ProcessingNode:
    """模拟处理节点"""

    def __init__(self, input_topic: Topic, output_topic: Topic, name: str):
        self.input_topic = input_topic
        self.output_topic = output_topic
        self.name = name
        self.publisher = Publisher(output_topic)
        self.processed_count = 0

    def process(self, msg: SensorData):
        """处理消息"""
        self.processed_count += 1
        # 模拟处理：将数据乘以系数
        processed_msg = SensorData(
            timestamp=msg.timestamp,
            data=msg.data * 1.5,
            frame_id=f"processed_{msg.frame_id}"
        )
        self.publisher.publish(processed_msg)
        print(f"[PROC] {self.name}: Processed {msg.frame_id} -> {processed_msg.frame_id}")

    def get_stats(self):
        return {
            'name': self.name,
            'processed': self.processed_count
        }


def main():
    print("=" * 60)
    print("发布-订阅模式模拟演示")
    print("=" * 60)

    # 创建话题
    sensor_topic = Topic("/sensor/data", SensorData)
    processed_topic = Topic("/sensor/processed", SensorData)

    # 创建节点
    sensor_node = SensorNode(sensor_topic, "temperature_sensor", publish_rate=5.0)

    processing_node = ProcessingNode(sensor_topic, processed_topic, "data_processor")

    # 创建订阅者
    def sensor_callback(msg):
        print(f"[SUB-RAW] Received: {msg}")

    def processed_callback(msg):
        print(f"[SUB-PROC] Received processed: {msg}")

    raw_subscriber = Subscriber(sensor_topic, sensor_callback, "raw_listener")
    processed_subscriber = Subscriber(processed_topic, processed_callback, "processed_listener")

    # 订阅处理节点的输入
    sensor_topic.subscribe(processing_node.process)

    # 启动传感器节点
    sensor_node.start()

    # 运行一段时间
    print("\n[INFO] Running simulation for 3 seconds...")
    time.sleep(3)

    # 停止
    sensor_node.stop()

    # 输出统计
    print("\n" + "=" * 60)
    print("仿真统计")
    print("=" * 60)
    print(f"Sensor Topic: {sensor_topic.get_stats()}")
    print(f"Processed Topic: {processed_topic.get_stats()}")
    print(f"Raw Subscriber: {raw_subscriber.get_stats()}")
    print(f"Processed Subscriber: {processed_subscriber.get_stats()}")
    print(f"Processing Node: {processing_node.get_stats()}")


if __name__ == "__main__":
    main()
```

### 4.2 运行通信模拟

```bash
python pubsub_simulation.py
```

**预期结果**：
- 输出传感器数据发布记录
- 输出处理节点转换结果
- 显示订阅者接收统计

## 5. 验收练习

### 练习 1：扩展仿真环境

创建文件 `exercise_robot_env.py`，实现：
1. 加载地面和机械臂
2. 在机械臂前方添加一个立方体
3. 输出立方体位置

```python
#!/usr/bin/env python3
"""
练习：创建机器人仿真环境
目标：加载机械臂和目标物体
"""

import pybullet as p
import pybullet_data


def create_robot_env():
    # TODO: 实现以下功能
    # 1. 连接物理引擎 (DIRECT 模式)
    # 2. 设置重力和资源路径
    # 3. 加载地面
    # 4. 加载 KUKA 机械臂
    # 5. 在位置 (0.5, 0.5, 0.1) 创建红色立方体
    # 6. 输出环境状态

    # 连接引擎
    client_id = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)

    # 加载地面
    plane_id = p.loadURDF("plane.urdf")
    print(f"[CHECK] Ground loaded: {plane_id >= 0}")

    # 加载机械臂
    robot_id = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True)
    print(f"[CHECK] Robot loaded: {robot_id >= 0}")

    # 创建立方体
    col_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.1, 0.1, 0.1])
    vis_shape = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.1, 0.1, 0.1],
                                     rgbaColor=[1, 0, 0, 1])
    box_id = p.createMultiBody(baseMass=1.0,
                                baseCollisionShapeIndex=col_shape,
                                baseVisualShapeIndex=vis_shape,
                                basePosition=[0.5, 0.5, 0.1])
    print(f"[CHECK] Box created at (0.5, 0.5, 0.1): {box_id >= 0}")

    # 验证
    pos, _ = p.getBasePositionAndOrientation(box_id)
    print(f"[RESULT] Box position: {pos}")

    p.disconnect()
    return True


if __name__ == "__main__":
    success = create_robot_env()
    print(f"\n[验收] 环境创建: {'通过' if success else '失败'}")
```

运行并验收：

```bash
python exercise_robot_env.py
```

**验收标准**：
- 输出 `[CHECK] Ground loaded: True`
- 输出 `[CHECK] Robot loaded: True`
- 输出 `[CHECK] Box created at (0.5, 0.5, 0.1): True`
- 输出 `[RESULT] Box position: (0.5, 0.5, 0.1)`

### 练习 2：实现 Service 模式模拟

创建文件 `exercise_service.py`，实现一次请求一次响应的通信模式：

```python
#!/usr/bin/env python3
"""
练习：实现 Service 通信模式模拟
目标：模拟参数配置服务
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class SetSpeedRequest:
    """设置速度请求"""
    speed: float


@dataclass
class SetSpeedResponse:
    """设置速度响应"""
    success: bool
    message: str
    previous_speed: float


class SpeedService:
    """速度配置服务"""

    def __init__(self):
        self.current_speed = 0.5

    def handle_request(self, request: SetSpeedRequest) -> SetSpeedResponse:
        """处理请求"""
        if request.speed < 0 or request.speed > 1.0:
            return SetSpeedResponse(
                success=False,
                message="Speed must be in range [0, 1.0]",
                previous_speed=self.current_speed
            )

        old_speed = self.current_speed
        self.current_speed = request.speed
        return SetSpeedResponse(
            success=True,
            message=f"Speed updated from {old_speed} to {request.speed}",
            previous_speed=old_speed
        )


def main():
    service = SpeedService()

    # 测试用例
    test_cases = [
        SetSpeedRequest(0.8),   # 正常请求
        SetSpeedRequest(1.5),   # 超出范围
        SetSpeedRequest(-0.1),  # 负值
        SetSpeedRequest(0.3),   # 正常请求
    ]

    print("=" * 50)
    print("Service 通信模式测试")
    print("=" * 50)

    for i, req in enumerate(test_cases):
        response = service.handle_request(req)
        print(f"\n[Test {i+1}] Request speed: {req.speed}")
        print(f"  Response: success={response.success}")
        print(f"  Message: {response.message}")
        print(f"  Previous speed: {response.previous_speed}")

    print("\n[验收] Service 模式测试完成")


if __name__ == "__main__":
    main()
```

运行：

```bash
python exercise_service.py
```

## 6. 验收清单

| 检查项 | 通过标准 |
|--------|----------|
| 理解三种通信机制 | 能说出 Topic/Service/Action 各自适用场景 |
| 运行基础仿真 | `sim_basics.py` 输出关节信息 |
| 运行发布订阅模拟 | `pubsub_simulation.py` 输出通信日志 |
| 完成练习 1 | 立方体位置输出正确 |
| 完成练习 2 | Service 响应符合预期 |

## 7. 常见问题排查

| 问题 | 可能原因 | 解决方案 |
|------|----------|----------|
| `pybullet` 导入失败 | 未安装依赖 | `pip install pybullet` |
| GUI 无法显示 | 无显示设备 | 使用 `--mode direct` |
| 仿真卡顿 | 步数过多 | 减少 `--steps` 参数 |
| 关节信息为空 | URDF 路径错误 | 检查 `pybullet_data.getDataPath()` |

## 8. 扩展阅读

- ROS2 官方教程：https://docs.ros.org/en/humble/Tutorials.html
- PyBullet 文档：https://pybullet.org/
- 机器人学基础：坐标变换、运动学、动力学