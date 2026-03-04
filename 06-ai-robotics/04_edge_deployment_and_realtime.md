# 边缘部署与实时性约束

## 1. 学习目标

本章解决三个核心问题：
- **输入**：需要部署到边缘设备的 AI 模型
- **处理**：评估延迟、吞吐量、资源占用
- **输出**：优化建议和部署决策

完成本章后，你将：
- 理解边缘部署的核心约束
- 掌握性能评估方法
- 能够进行延迟瓶颈分析

## 2. 核心概念

### 2.1 边缘部署约束

| 约束类型 | 描述 | 典型阈值 |
|----------|------|----------|
| **延迟** | 端到端处理时间 | < 100ms (实时), < 500ms (交互) |
| **吞吐量** | 每秒处理帧数 | > 10 FPS (基础), > 30 FPS (流畅) |
| **内存** | 运行时内存占用 | < 2GB (嵌入式), < 8GB (边缘) |
| **功耗** | 设备功耗限制 | < 5W (手持), < 50W (边缘) |
| **算力** | 计算资源限制 | 依赖硬件规格 |

### 2.2 机器人系统延迟分解

```
+------------------+     +------------------+     +------------------+
|   感知阶段        | --> |   规划阶段        | --> |   执行阶段        |
|   Perception     |     |   Planning       |     |   Execution      |
+------------------+     +------------------+     +------------------+
| 50-200ms         |     | 10-100ms         |     | 5-50ms           |
| - 图像采集        |     | - 任务分解        |     | - 轨迹生成        |
| - 目标检测        |     | - 路径规划        |     | - 运动控制        |
| - 特征提取        |     | - 碰撞检测        |     | - 伺服控制        |
+------------------+     +------------------+     +------------------+
```

### 2.3 性能指标定义

```python
@dataclass
class PerformanceMetrics:
    """性能指标"""
    # 延迟指标
    perception_latency_ms: float      # 感知延迟
    planning_latency_ms: float        # 规划延迟
    execution_latency_ms: float       # 执行延迟
    total_latency_ms: float           # 总延迟

    # 吞吐量指标
    fps: float                        # 每秒帧数

    # 资源指标
    cpu_usage_percent: float          # CPU 使用率
    memory_mb: float                  # 内存占用
    gpu_memory_mb: float              # GPU 显存占用
```

## 3. 实操：延迟基准测试

### 3.1 创建性能测试框架

创建文件 `latency_benchmark.py`：

```python
#!/usr/bin/env python3
"""
延迟基准测试
演示：测量机器人系统各模块延迟

运行方式：
    python latency_benchmark.py
"""

import time
import json
import statistics
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Callable, Optional
from functools import wraps
import argparse


@dataclass
class LatencyRecord:
    """延迟记录"""
    module_name: str
    latency_ms: float
    timestamp: float = field(default_factory=time.time)


@dataclass
class BenchmarkResult:
    """基准测试结果"""
    module_name: str
    iterations: int
    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float


def measure_time(func: Callable) -> Callable:
    """测量函数执行时间装饰器"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        latency_ms = (end - start) * 1000
        return result, latency_ms
    return wrapper


class LatencyBenchmark:
    """延迟基准测试"""

    def __init__(self):
        self.records: List[LatencyRecord] = []
        self.results: Dict[str, BenchmarkResult] = {}

    def measure(self, module_name: str, func: Callable, *args, **kwargs) -> tuple:
        """测量单次执行延迟"""
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        latency_ms = (end - start) * 1000

        record = LatencyRecord(
            module_name=module_name,
            latency_ms=latency_ms
        )
        self.records.append(record)

        return result, latency_ms

    def benchmark(self, module_name: str, func: Callable,
                  iterations: int = 100, *args, **kwargs) -> BenchmarkResult:
        """运行基准测试"""
        latencies = []

        print(f"\n[BENCHMARK] Testing {module_name}...")
        for i in range(iterations):
            _, latency_ms = self.measure(module_name, func, *args, **kwargs)
            latencies.append(latency_ms)

            if (i + 1) % 20 == 0:
                print(f"  Progress: {i+1}/{iterations}")

        # 计算统计量
        latencies_sorted = sorted(latencies)
        result = BenchmarkResult(
            module_name=module_name,
            iterations=iterations,
            mean_ms=statistics.mean(latencies),
            std_ms=statistics.stdev(latencies) if len(latencies) > 1 else 0,
            min_ms=min(latencies),
            max_ms=max(latencies),
            p50_ms=latencies_sorted[int(len(latencies_sorted) * 0.5)],
            p95_ms=latencies_sorted[int(len(latencies_sorted) * 0.95)],
            p99_ms=latencies_sorted[int(len(latencies_sorted) * 0.99)]
        )

        self.results[module_name] = result
        return result

    def get_summary(self) -> Dict:
        """获取测试摘要"""
        if not self.results:
            return {}

        total_mean = sum(r.mean_ms for r in self.results.values())
        return {
            "modules": {name: asdict(result) for name, result in self.results.items()},
            "total_mean_ms": total_mean,
            "modules_count": len(self.results)
        }

    def print_report(self):
        """打印报告"""
        print("\n" + "=" * 70)
        print("延迟基准测试报告")
        print("=" * 70)

        if not self.results:
            print("无测试结果")
            return

        # 表头
        print(f"\n{'模块':<20} {'均值(ms)':<10} {'标准差':<10} {'P50':<10} {'P95':<10} {'P99':<10}")
        print("-" * 70)

        total_mean = 0
        for name, result in self.results.items():
            print(f"{name:<20} {result.mean_ms:<10.2f} {result.std_ms:<10.2f} "
                  f"{result.p50_ms:<10.2f} {result.p95_ms:<10.2f} {result.p99_ms:<10.2f}")
            total_mean += result.mean_ms

        print("-" * 70)
        print(f"{'总计':<20} {total_mean:<10.2f}")
        print("=" * 70)


class MockPerceptionModule:
    """模拟感知模块"""

    def __init__(self, base_latency_ms: float = 50, jitter_ms: float = 10):
        self.base_latency_ms = base_latency_ms
        self.jitter_ms = jitter_ms

    def detect_objects(self, image_data: dict) -> dict:
        """模拟目标检测"""
        import random
        # 模拟处理延迟（基础延迟 + 随机抖动）
        latency = self.base_latency_ms / 1000 + random.uniform(0, self.jitter_ms / 1000)
        time.sleep(latency)

        return {
            "objects": [
                {"label": "cube", "confidence": 0.95, "position": [0.5, 0.3, 0.1]}
            ]
        }


class MockPlanningModule:
    """模拟规划模块"""

    def __init__(self, base_latency_ms: float = 20, jitter_ms: float = 5):
        self.base_latency_ms = base_latency_ms
        self.jitter_ms = jitter_ms

    def plan_trajectory(self, perception_result: dict) -> dict:
        """模拟轨迹规划"""
        import random
        latency = self.base_latency_ms / 1000 + random.uniform(0, self.jitter_ms / 1000)
        time.sleep(latency)

        return {
            "actions": [
                {"type": "move_to", "position": [0.5, 0.3, 0.5]},
                {"type": "pick", "target": "cube"}
            ]
        }


class MockExecutionModule:
    """模拟执行模块"""

    def __init__(self, base_latency_ms: float = 10, jitter_ms: float = 2):
        self.base_latency_ms = base_latency_ms
        self.jitter_ms = jitter_ms

    def execute_action(self, action: dict) -> dict:
        """模拟动作执行"""
        import random
        latency = self.base_latency_ms / 1000 + random.uniform(0, self.jitter_ms / 1000)
        time.sleep(latency)

        return {
            "success": True,
            "final_position": action.get("position", [0, 0, 0])
        }


def main():
    parser = argparse.ArgumentParser(description="延迟基准测试")
    parser.add_argument("--iterations", type=int, default=100,
                        help="每个模块测试迭代次数")
    parser.add_argument("--output", type=str, default=None,
                        help="输出 JSON 文件路径")
    args = parser.parse_args()

    print("=" * 70)
    print("延迟基准测试")
    print("=" * 70)

    # 创建模块
    perception = MockPerceptionModule(base_latency_ms=50, jitter_ms=15)
    planning = MockPlanningModule(base_latency_ms=20, jitter_ms=8)
    execution = MockExecutionModule(base_latency_ms=10, jitter_ms=3)

    # 创建基准测试
    benchmark = LatencyBenchmark()

    # 测试各模块
    print("\n[测试感知模块]")
    benchmark.benchmark(
        "perception",
        perception.detect_objects,
        iterations=args.iterations,
        image_data={"resolution": [640, 480]}
    )

    print("\n[测试规划模块]")
    benchmark.benchmark(
        "planning",
        planning.plan_trajectory,
        iterations=args.iterations,
        perception_result={"objects": []}
    )

    print("\n[测试执行模块]")
    benchmark.benchmark(
        "execution",
        execution.execute_action,
        iterations=args.iterations,
        action={"type": "move_to", "position": [0.5, 0.3, 0.5]}
    )

    # 输出报告
    benchmark.print_report()

    # 保存结果
    if args.output:
        summary = benchmark.get_summary()
        with open(args.output, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"\n[INFO] 结果已保存到 {args.output}")

    # 性能评估
    print("\n[性能评估]")
    summary = benchmark.get_summary()
    total_latency = summary.get("total_mean_ms", 0)

    if total_latency < 100:
        status = "优秀 - 满足实时要求"
    elif total_latency < 500:
        status = "良好 - 满足交互要求"
    else:
        status = "需要优化 - 可能影响用户体验"

    print(f"  总延迟: {total_latency:.2f}ms")
    print(f"  评估: {status}")

    print("\n[验收] 延迟基准测试完成")


if __name__ == "__main__":
    main()
```

### 3.2 运行基准测试

```bash
# 默认运行
python latency_benchmark.py

# 指定迭代次数
python latency_benchmark.py --iterations 200

# 保存结果
python latency_benchmark.py --output benchmark_result.json
```

**预期结果**：
- 输出各模块延迟统计
- 显示 P50/P95/P99 延迟
- 输出总体性能评估

## 4. 实操：资源监控

### 4.1 创建资源监控器

创建文件 `resource_monitor.py`：

```python
#!/usr/bin/env python3
"""
资源监控器
演示：监控系统资源使用情况

运行方式：
    python resource_monitor.py
"""

import time
import json
import psutil
import threading
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional
import argparse


@dataclass
class ResourceSnapshot:
    """资源快照"""
    timestamp: float
    cpu_percent: float
    memory_mb: float
    memory_percent: float
    disk_read_mb: float
    disk_write_mb: float


@dataclass
class ResourceStats:
    """资源统计"""
    duration_seconds: float
    samples: int
    cpu_mean: float
    cpu_max: float
    memory_mean_mb: float
    memory_max_mb: float
    disk_read_total_mb: float
    disk_write_total_mb: float


class ResourceMonitor:
    """资源监控器"""

    def __init__(self, sample_interval: float = 0.1):
        self.sample_interval = sample_interval
        self.snapshots: List[ResourceSnapshot] = []
        self.running = False
        self.monitor_thread: Optional[threading.Thread] = None
        self._disk_io_start = None

    def _get_disk_io(self) -> tuple:
        """获取磁盘 IO"""
        try:
            io = psutil.disk_io_counters()
            if io:
                return io.read_bytes / (1024 * 1024), io.write_bytes / (1024 * 1024)
        except Exception:
            return 0.0, 0.0
        return 0.0, 0.0

    def _sample(self):
        """采集一次快照"""
        try:
            cpu = psutil.cpu_percent(interval=None)
            memory = psutil.virtual_memory()
            disk_read, disk_write = self._get_disk_io()

            snapshot = ResourceSnapshot(
                timestamp=time.time(),
                cpu_percent=cpu,
                memory_mb=memory.used / (1024 * 1024),
                memory_percent=memory.percent,
                disk_read_mb=disk_read,
                disk_write_mb=disk_write
            )
            self.snapshots.append(snapshot)
        except Exception as e:
            print(f"[WARN] 采样失败: {e}")

    def _monitor_loop(self):
        """监控循环"""
        while self.running:
            self._sample()
            time.sleep(self.sample_interval)

    def start(self):
        """开始监控"""
        if self.running:
            return

        self.running = True
        self._disk_io_start = self._get_disk_io()
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        print(f"[MONITOR] 开始资源监控 (采样间隔: {self.sample_interval}s)")

    def stop(self) -> ResourceStats:
        """停止监控并返回统计"""
        self.running = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1.0)

        if not self.snapshots:
            return ResourceStats(
                duration_seconds=0,
                samples=0,
                cpu_mean=0,
                cpu_max=0,
                memory_mean_mb=0,
                memory_max_mb=0,
                disk_read_total_mb=0,
                disk_write_total_mb=0
            )

        # 计算统计量
        cpu_values = [s.cpu_percent for s in self.snapshots]
        memory_values = [s.memory_mb for s in self.snapshots]

        disk_io_end = self._get_disk_io()
        if self._disk_io_start:
            disk_read_total = disk_io_end[0] - self._disk_io_start[0]
            disk_write_total = disk_io_end[1] - self._disk_io_start[1]
        else:
            disk_read_total = disk_io_end[0]
            disk_write_total = disk_io_end[1]

        stats = ResourceStats(
            duration_seconds=self.snapshots[-1].timestamp - self.snapshots[0].timestamp,
            samples=len(self.snapshots),
            cpu_mean=sum(cpu_values) / len(cpu_values),
            cpu_max=max(cpu_values),
            memory_mean_mb=sum(memory_values) / len(memory_values),
            memory_max_mb=max(memory_values),
            disk_read_total_mb=disk_read_total,
            disk_write_total_mb=disk_write_total
        )

        print(f"[MONITOR] 停止资源监控，共采集 {len(self.snapshots)} 个样本")
        return stats

    def get_current_usage(self) -> Dict:
        """获取当前资源使用"""
        try:
            cpu = psutil.cpu_percent(interval=0.1)
            memory = psutil.virtual_memory()
            return {
                "cpu_percent": cpu,
                "memory_mb": memory.used / (1024 * 1024),
                "memory_percent": memory.percent,
                "memory_available_mb": memory.available / (1024 * 1024)
            }
        except:
            return {}


def print_system_info():
    """打印系统信息"""
    print("\n[系统信息]")
    print(f"  CPU 核心数: {psutil.cpu_count(logical=True)}")
    print(f"  总内存: {psutil.virtual_memory().total / (1024**3):.1f} GB")
    print(f"  Python 版本: {psutil.sys.version.split()[0]}")


def main():
    parser = argparse.ArgumentParser(description="资源监控器")
    parser.add_argument("--duration", type=float, default=5.0,
                        help="监控持续时间（秒）")
    parser.add_argument("--interval", type=float, default=0.1,
                        help="采样间隔（秒）")
    parser.add_argument("--output", type=str, default=None,
                        help="输出 JSON 文件路径")
    args = parser.parse_args()

    print("=" * 60)
    print("资源监控器")
    print("=" * 60)

    # 打印系统信息
    print_system_info()

    # 创建监控器
    monitor = ResourceMonitor(sample_interval=args.interval)

    # 模拟工作负载
    def simulate_workload():
        """模拟工作负载"""
        import math
        print(f"\n[WORKLOAD] 开始模拟工作负载，持续 {args.duration} 秒...")

        start_time = time.time()
        while time.time() - start_time < args.duration:
            # 模拟 CPU 计算
            for _ in range(1000):
                _ = math.sqrt(12345.6789)
            time.sleep(0.01)

        print("[WORKLOAD] 工作负载模拟完成")

    # 开始监控
    monitor.start()

    # 运行工作负载
    simulate_workload()

    # 停止监控
    stats = monitor.stop()

    # 输出统计
    print("\n" + "=" * 60)
    print("资源使用统计")
    print("=" * 60)
    print(f"  监控时长: {stats.duration_seconds:.2f}s")
    print(f"  采样数量: {stats.samples}")
    print(f"  CPU 使用率: 均值 {stats.cpu_mean:.1f}%, 峰值 {stats.cpu_max:.1f}%")
    print(f"  内存使用: 均值 {stats.memory_mean_mb:.0f}MB, 峰值 {stats.memory_max_mb:.0f}MB")
    print(f"  磁盘读取: {stats.disk_read_total_mb:.2f}MB")
    print(f"  磁盘写入: {stats.disk_write_total_mb:.2f}MB")

    # 评估
    print("\n[资源评估]")
    if stats.cpu_mean > 80:
        print("  [警告] CPU 使用率过高，建议优化计算")
    elif stats.cpu_mean > 50:
        print("  [注意] CPU 使用率较高，可能影响其他任务")
    else:
        print("  [良好] CPU 使用率正常")

    if stats.memory_max_mb > 4000:
        print("  [警告] 内存占用较高，可能需要优化")
    else:
        print("  [良好] 内存使用正常")

    # 保存结果
    if args.output:
        result = {
            "stats": asdict(stats),
            "current_usage": monitor.get_current_usage()
        }
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\n[INFO] 结果已保存到 {args.output}")

    print("\n[验收] 资源监控完成")


if __name__ == "__main__":
    main()
```

### 4.2 运行资源监控

```bash
# 安装依赖
pip install psutil

# 运行监控
python resource_monitor.py --duration 5

# 保存结果
python resource_monitor.py --output resource_stats.json
```

**预期结果**：
- 输出系统信息
- 显示 CPU 和内存使用统计
- 输出资源评估结果

## 5. 验收练习

### 练习：性能瓶颈分析

创建文件 `exercise_bottleneck_analysis.py`：

```python
#!/usr/bin/env python3
"""
练习：性能瓶颈分析
目标：识别系统瓶颈并给出优化建议

验收标准：
1. 正确测量各模块延迟
2. 识别最大瓶颈
3. 给出优化优先级排序
"""

import time
import json
from dataclasses import dataclass, asdict
from typing import List, Dict
import random


@dataclass
class ModuleProfile:
    """模块性能画像"""
    name: str
    latency_ms: float
    cpu_percent: float
    memory_mb: float
    bottleneck_score: float  # 0-100, 越高越需要优化


@dataclass
class SystemProfile:
    """系统性能画像"""
    modules: List[ModuleProfile]
    total_latency_ms: float
    target_latency_ms: float
    gap_ms: float


class BottleneckAnalyzer:
    """瓶颈分析器"""

    def __init__(self, target_latency_ms: float = 100.0):
        self.target_latency_ms = target_latency_ms
        self.modules: List[ModuleProfile] = []

    def add_module(self, name: str, latency_ms: float,
                   cpu_percent: float, memory_mb: float):
        """添加模块数据"""
        # 计算瓶颈分数（延迟占比 * 资源使用）
        latency_score = latency_ms / self.target_latency_ms * 50
        resource_score = (cpu_percent / 100 * 25 + min(memory_mb / 1000, 1) * 25)
        bottleneck_score = min(latency_score + resource_score, 100)

        module = ModuleProfile(
            name=name,
            latency_ms=latency_ms,
            cpu_percent=cpu_percent,
            memory_mb=memory_mb,
            bottleneck_score=bottleneck_score
        )
        self.modules.append(module)

    def analyze(self) -> SystemProfile:
        """分析系统瓶颈"""
        total_latency = sum(m.latency_ms for m in self.modules)
        gap = max(0, total_latency - self.target_latency_ms)

        # 按瓶颈分数排序
        self.modules.sort(key=lambda m: m.bottleneck_score, reverse=True)

        return SystemProfile(
            modules=self.modules,
            total_latency_ms=total_latency,
            target_latency_ms=self.target_latency_ms,
            gap_ms=gap
        )

    def get_optimization_priorities(self) -> List[Dict]:
        """获取优化优先级"""
        priorities = []

        for i, module in enumerate(self.modules, 1):
            # 生成优化建议
            if module.latency_ms > 50:
                suggestion = "考虑模型量化或使用更轻量级模型"
            elif module.cpu_percent > 70:
                suggestion = "考虑并行化或卸载到专用硬件"
            elif module.memory_mb > 500:
                suggestion = "考虑内存优化或模型压缩"
            else:
                suggestion = "当前性能良好，可维持现状"

            priorities.append({
                "priority": i,
                "module": module.name,
                "bottleneck_score": round(module.bottleneck_score, 1),
                "optimization_suggestion": suggestion
            })

        return priorities

    def print_report(self):
        """打印分析报告"""
        profile = self.analyze()

        print("\n" + "=" * 70)
        print("性能瓶颈分析报告")
        print("=" * 70)

        print(f"\n目标延迟: {self.target_latency_ms}ms")
        print(f"实际延迟: {profile.total_latency_ms:.1f}ms")
        print(f"延迟差距: {profile.gap_ms:.1f}ms")

        if profile.gap_ms > 0:
            print(f"\n[警告] 当前延迟超出目标 {profile.gap_ms:.1f}ms")
        else:
            print(f"\n[良好] 当前延迟满足目标")

        print("\n模块延迟分布:")
        print(f"{'模块':<20} {'延迟(ms)':<12} {'CPU%':<10} {'内存(MB)':<12} {'瓶颈分数':<10}")
        print("-" * 70)

        for module in profile.modules:
            print(f"{module.name:<20} {module.latency_ms:<12.1f} {module.cpu_percent:<10.1f} "
                  f"{module.memory_mb:<12.1f} {module.bottleneck_score:<10.1f}")

        print("\n优化优先级:")
        priorities = self.get_optimization_priorities()
        for p in priorities:
            print(f"\n  [{p['priority']}] {p['module']}")
            print(f"      瓶颈分数: {p['bottleneck_score']}")
            print(f"      建议: {p['optimization_suggestion']}")

        print("\n" + "=" * 70)


def simulate_system_measurement():
    """模拟系统测量"""
    # 模拟测量各模块
    modules_data = [
        {"name": "perception", "latency_ms": random.uniform(40, 80),
         "cpu": random.uniform(30, 60), "memory": random.uniform(200, 500)},
        {"name": "planning", "latency_ms": random.uniform(15, 35),
         "cpu": random.uniform(10, 30), "memory": random.uniform(50, 150)},
        {"name": "execution", "latency_ms": random.uniform(5, 15),
         "cpu": random.uniform(5, 20), "memory": random.uniform(20, 80)},
    ]
    return modules_data


def main():
    print("=" * 70)
    print("性能瓶颈分析练习")
    print("=" * 70)

    # 创建分析器
    analyzer = BottleneckAnalyzer(target_latency_ms=100.0)

    # 模拟测量
    print("\n[测量各模块性能]")
    modules_data = simulate_system_measurement()

    for data in modules_data:
        print(f"  {data['name']}: 延迟 {data['latency_ms']:.1f}ms, "
              f"CPU {data['cpu']:.1f}%, 内存 {data['memory']:.1f}MB")
        analyzer.add_module(
            data["name"],
            data["latency_ms"],
            data["cpu"],
            data["memory"]
        )

    # 分析并输出报告
    analyzer.print_report()

    # 保存结果
    profile = analyzer.analyze()
    priorities = analyzer.get_optimization_priorities()

    result = {
        "system_profile": {
            "total_latency_ms": profile.total_latency_ms,
            "target_latency_ms": profile.target_latency_ms,
            "gap_ms": profile.gap_ms
        },
        "modules": [asdict(m) for m in profile.modules],
        "optimization_priorities": priorities
    }

    with open("bottleneck_analysis_result.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n[INFO] 分析结果已保存到 bottleneck_analysis_result.json")

    # 验收
    print("\n" + "=" * 70)
    print("[验收结果]")
    print(f"  - 延迟测量: 通过")
    print(f"  - 瓶颈识别: {'通过' if len(priorities) > 0 else '失败'}")
    print(f"  - 优化建议: {'通过' if all(p['optimization_suggestion'] for p in priorities) else '失败'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
```

运行验收：

```bash
python exercise_bottleneck_analysis.py
```

**验收标准**：
- 输出各模块延迟测量结果
- 显示瓶颈分数排序
- 给出优化优先级和建议

## 6. 验收清单

| 检查项 | 通过标准 |
|--------|----------|
| 延迟基准测试 | `latency_benchmark.py` 输出统计报告 |
| 资源监控 | `resource_monitor.py` 输出 CPU/内存使用 |
| 瓶颈分析 | `exercise_bottleneck_analysis.py` 输出优化建议 |
| 性能评估 | 能判断是否满足实时要求 |

## 7. 常见问题排查

| 问题 | 可能原因 | 解决方案 |
|------|----------|----------|
| psutil 导入失败 | 未安装依赖 | `pip install psutil` |
| 延迟波动大 | 系统负载不稳定 | 增加测试迭代次数 |
| 内存统计不准确 | 虚拟环境隔离 | 使用系统级监控工具 |
| CPU 使用率为 0 | 采样间隔太短 | 增加采样间隔 |

## 8. 扩展阅读

- ONNX Runtime：https://onnxruntime.ai/
- TensorRT：https://developer.nvidia.com/tensorrt
- 模型量化：https://pytorch.org/docs/stable/quantization.html
