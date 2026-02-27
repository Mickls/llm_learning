# 特征工程与 Baseline 思维

## 1. 这节课学完要做到什么

- 能构建一个可信 baseline
- 能做多轮特征迭代并记录收益

## 2. baseline 的作用

baseline 是“最小可用参照”，没有它就无法证明提升来自哪里。

## 3. 特征工程常见方法

- 数值：标准化、分桶
- 类别：one-hot、频次编码
- 文本：长度、关键词、TF-IDF

## 4. 实操流程

- `exp_001`：最小特征 + 逻辑回归
- `exp_002`：加统计特征
- `exp_003`：加类别特征

先创建最小工程文件：

```bash
mkdir -p configs results
```

依赖说明（为什么用这些库）：

- `scikit-learn`：快速做分类模型与指标评估
- `json`：把每轮实验结果结构化保存，便于比对
- `argparse`：支持用配置文件切换实验，避免手改代码

依赖安装：

```bash
pip install scikit-learn
```

若安装失败：这是阻塞项，不允许跳过 `exp_003` 或 `compare_table`。请立即停止并向 Leader/用户上报失败命令和报错信息。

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

- `parse_simple_yaml`：把简化配置读成字典，让实验参数可配置化
- `StandardScaler`：标准化特征，提升线性模型收敛稳定性
- `LogisticRegression` / `RandomForestClassifier`：构造 baseline 与非线性对照
- `f1_score`：统一指标，确保实验可横向比较
- `json.dump`：保存每轮结果，避免“看终端忘记录”

创建配置文件：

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

运行命令：

```bash
python run_experiment.py --config configs/exp_001.yaml
python run_experiment.py --config configs/exp_002.yaml
python run_experiment.py --config configs/exp_003.yaml
```

预期结果：

- 生成 3 份结果文件
- 可做横向对比

结果解读：

- 先看 `f1`：判断效果优劣
- 再看 `train_sec`：判断训练成本
- 若分数接近但耗时差异大：早期优先选更快模型作为 baseline

把 3 个 JSON 汇总为对比表（生成 `results/compare_table.md`）：

```bash
python - <<'PY'
import json, glob

rows = []
for p in sorted(glob.glob('results/exp_*.json')):
    with open(p, 'r', encoding='utf-8') as f:
        rows.append(json.load(f))

with open('results/compare_table.md', 'w', encoding='utf-8') as f:
    f.write('| config | model | f1 | train_sec |\\n')
    f.write('|---|---|---:|---:|\\n')
    for r in rows:
        f.write(f"| {r['config']} | {r['model']} | {r['f1']:.4f} | {r['train_sec']:.4f} |\n")
print('wrote results/compare_table.md')
PY
```

检查：

```bash
ls -la results/
```

## 5. 实验记录模板

`experiment-tracker.md` 每轮至少写：

- 改动点
- 指标变化
- 训练耗时
- 下一步计划

## 6. 常见错误

- 同时改太多，无法归因
- 结果未固定随机种子
- 直接运行文档命令但缺少脚本/配置文件
  - 处理：按本节提供的 `run_experiment.py` 和 `configs/*.yaml` 先补齐再运行

## 7. 作业

1. 完成 3 轮实验并记录
2. 输出 `results/compare_table.md`
3. 给出下一轮最优先改进方向

## 8. 验收标准

- 每轮改动与收益可追溯
- 结论有数据支撑
- `results/exp_001.json`、`results/exp_002.json`、`results/exp_003.json`、`results/compare_table.md` 全部存在
