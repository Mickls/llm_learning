# 特征工程与 Baseline 思维

## 1. 学习目标

完成本节后，你应该能：

- 构建一个可信 baseline
- 做多轮特征迭代并记录收益

## 2. baseline 的作用

baseline 是"最小可用参照"，没有它就无法证明提升来自哪里。

### 2.1 好的 baseline 特点

| 特点 | 说明 |
|------|------|
| 可复现 | 固定随机种子，记录所有参数 |
| 可解释 | 能说明为什么选这个模型和特征 |
| 可迭代 | 后续改动有明确对比基准 |

## 3. 特征工程常见方法

### 3.1 数值特征

| 方法 | 适用场景 |
|------|---------|
| 标准化 | 特征量纲差异大 |
| 分桶 | 非线性关系 |

### 3.2 类别特征

| 方法 | 适用场景 |
|------|---------|
| one-hot | 类别数少 |
| 频次编码 | 类别数多且有频次含义 |

### 3.3 文本特征

| 方法 | 适用场景 |
|------|---------|
| 长度 | 快速基线 |
| 关键词 | 特定领域 |
| TF-IDF | 通用文本 |

## 4. 实操流程

### 4.1 实验设计

| 实验编号 | 内容 |
|---------|------|
| `exp_001` | 最小特征 + 逻辑回归 |
| `exp_002` | 加统计特征（随机森林） |
| `exp_003` | 调参优化（随机森林） |

### 4.2 创建工程文件

命令格式：

- `mkdir -p <目录1> <目录2> ...`

```bash
mkdir -p configs results
```

### 4.3 依赖安装

```bash
pip install scikit-learn
```

若安装失败：请先记录失败命令与报错信息，排查依赖源、Python 环境与网络连通性后再重试。

### 4.4 依赖说明

| 包/模块 | 用途 |
|---------|------|
| `scikit-learn` | 快速做分类模型与指标评估 |
| `json` | 把每轮实验结果结构化保存，便于比对 |
| `argparse` | 支持用配置文件切换实验，避免手改代码 |

### 4.5 创建实验脚本

命令格式：

- `cat > <文件名> <<'PY' ... PY`

创建 `run_experiment.py`：

```bash
cat > run_experiment.py <<'PY'
import argparse
import json
import os
import time

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def parse_simple_yaml(path: str) -> dict:
    cfg = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            cfg[k.strip()] = v.strip()
    return cfg


def to_number(value: str):
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg_raw = parse_simple_yaml(args.config)
    cfg = {k: to_number(v) for k, v in cfg_raw.items()}

    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if cfg.get("use_scaler", False):
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_valid = scaler.transform(X_valid)

    model_name = cfg.get("model", "logistic")
    if model_name == "logistic":
        model = LogisticRegression(max_iter=int(cfg.get("max_iter", 2000)), random_state=42)
    elif model_name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=int(cfg.get("n_estimators", 200)),
            max_depth=None
            if str(cfg.get("max_depth", "none")).lower() == "none"
            else int(cfg.get("max_depth")),
            random_state=42,
        )
    else:
        raise ValueError(f"unsupported model: {model_name}")

    t0 = time.time()
    model.fit(X_train, y_train)
    pred = model.predict(X_valid)
    sec = time.time() - t0

    result = {
        "config": os.path.basename(args.config),
        "model": model_name,
        "f1": f1_score(y_valid, pred),
        "train_sec": sec,
    }

    os.makedirs("results", exist_ok=True)
    out = os.path.join("results", os.path.basename(args.config).replace(".yaml", ".json"))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(result)


if __name__ == "__main__":
    main()
PY
```

关键调用说明：

| 函数/类 | 作用 |
|---------|------|
| `parse_simple_yaml` | 把简化配置读成字典，让实验参数可配置化 |
| `StandardScaler` | 标准化特征，提升线性模型收敛稳定性 |
| `LogisticRegression` / `RandomForestClassifier` | 构造 baseline 与非线性对照 |
| `f1_score` | 统一指标，确保实验可横向比较 |
| `json.dump` | 保存每轮结果，避免"看终端忘记录" |

### 4.6 创建配置文件

`configs/exp_001.yaml`

```bash
cat > configs/exp_001.yaml <<'EOF_CFG'
model: logistic
use_scaler: true
max_iter: 2000
EOF_CFG
```

`configs/exp_002.yaml`

```bash
cat > configs/exp_002.yaml <<'EOF_CFG'
model: random_forest
n_estimators: 200
max_depth: none
EOF_CFG
```

`configs/exp_003.yaml`

```bash
cat > configs/exp_003.yaml <<'EOF_CFG'
model: random_forest
n_estimators: 500
max_depth: 8
EOF_CFG
```

### 4.7 运行实验

```bash
python run_experiment.py --config configs/exp_001.yaml
python run_experiment.py --config configs/exp_002.yaml
python run_experiment.py --config configs/exp_003.yaml
```

预期结果：

| 输出项 | 说明 |
|-------|------|
| 终端输出 | 每个实验的 JSON 结果 |
| `results/exp_001.json` | 实验 1 结果 |
| `results/exp_002.json` | 实验 2 结果 |
| `results/exp_003.json` | 实验 3 结果 |

### 4.8 结果解读

| 关注项 | 说明 |
|-------|------|
| `f1` | 判断效果优劣 |
| `train_sec` | 判断训练成本 |
| 分数接近但耗时差异大 | 早期优先选更快模型作为 baseline |

### 4.9 生成对比表

把 3 个 JSON 汇总为对比表（生成 `results/compare_table.md`）：

```bash
python - <<'PY'
import json, glob

rows = []
for p in sorted(glob.glob('results/exp_*.json')):
    with open(p, 'r', encoding='utf-8') as f:
        rows.append(json.load(f))

with open('results/compare_table.md', 'w', encoding='utf-8') as f:
    f.write('| config | model | f1 | train_sec |\n')
    f.write('|---|---|---:|---:|\n')
    for r in rows:
        f.write(f"| {r['config']} | {r['model']} | {r['f1']:.4f} | {r['train_sec']:.4f} |\n")
print('wrote results/compare_table.md')
PY
```

### 4.10 检查输出

```bash
ls -la results/
```

预期结果：

- `results/` 目录下有 `exp_001.json`、`exp_002.json`、`exp_003.json`、`compare_table.md`

## 5. 实验记录模板

`experiment-tracker.md` 每轮至少写：

| 字段 | 说明 |
|------|------|
| 改动点 | 本次实验做了什么改动 |
| 指标变化 | F1 分数变化 |
| 训练耗时 | 训练时间 |
| 下一步计划 | 下一轮要做什么 |

模板示例：

```markdown
# Experiment Tracker

## Exp-001: 逻辑回归 baseline
- 改动点：最小特征 + 标准化
- 指标变化：F1 = 0.xxxx
- 训练耗时：填写实测值（秒）
- 下一步：尝试树模型

## Exp-002: 随机森林对照
- 改动点：切换到随机森林
- 指标变化：F1 = 0.xxxx
- 训练耗时：填写实测值（秒）
- 下一步：调参优化

## Exp-003: 调参优化
- 改动点：n_estimators=500, max_depth=8
- 指标变化：F1 = 0.xxxx
- 训练耗时：填写实测值（秒）
- 下一步：特征工程
```

## 6. 常见错误

| 错误 | 处理方法 |
|------|---------|
| 同时改太多，无法归因 | 每轮只改一个变量 |
| 结果未固定随机种子 | 在代码中设置 `random_state=42` |
| 直接运行文档命令但缺少脚本/配置文件 | 按本节提供的 `run_experiment.py` 和 `configs/*.yaml` 先补齐再运行 |

## 7. 作业

| 编号 | 作业内容 | 验收标准 | 关联知识点 |
|------|---------|---------|-----------|
| 1 | 完成 3 轮实验并记录 | `results/exp_001.json`、`exp_002.json`、`exp_003.json` 存在 | 实验设计 |
| 2 | 输出 `results/compare_table.md` | 表格格式正确 | 结果汇总 |
| 3 | 给出下一轮最优先改进方向 | 改进方向有依据 | baseline 思维 |
| 4 | 填写 `experiment-tracker.md` | 至少 3 条记录 | 实验记录 |

## 8. 验收标准

- 每轮改动与收益可追溯
- 结论有数据支撑
- `results/exp_001.json`、`results/exp_002.json`、`results/exp_003.json`、`results/compare_table.md` 全部存在

## 9. 自检命令

完成本节后，运行以下命令确认达成：

```bash
# 运行三组实验
python run_experiment.py --config configs/exp_001.yaml
python run_experiment.py --config configs/exp_002.yaml
python run_experiment.py --config configs/exp_003.yaml

# 检查结果文件
ls -la results/exp_001.json results/exp_002.json results/exp_003.json results/compare_table.md

# 查看对比表
cat results/compare_table.md
```

预期结果：

- 三个 JSON 文件都存在
- `compare_table.md` 存在且格式正确
- 对比表包含三个实验的结果
