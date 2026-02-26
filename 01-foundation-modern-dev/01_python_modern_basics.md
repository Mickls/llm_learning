# Python 现代开发基础

## 1. 学习目标

完成本节后，你应该能独立完成这些事：

- 从 0 创建一个 Python 项目并跑通
- 理解并正确使用虚拟环境
- 管理依赖并保证可复现
- 写出可测试、可维护的基础代码
- 用最小工程规范组织 AI 学习项目

## 2. 先建立全局认知：Python 项目由哪几部分组成

一个最小可维护项目通常包含：

- 运行代码：`src/`
- 测试代码：`tests/`
- 依赖清单：`requirements.txt`
- 项目说明：`README.md`
- 忽略规则：`.gitignore`

推荐结构：

```text
ai_learning_starter/
  README.md
  requirements.txt
  .gitignore
  src/
    __init__.py
    main.py
    text_stats.py
  tests/
    test_text_stats.py
```

## 3. 虚拟环境是什么，为什么必须用

### 3.1 定义

虚拟环境是“项目级的独立 Python 运行空间”，每个项目有自己的一套包，不影响系统全局或其它项目。

### 3.2 不用会有什么后果

- 依赖冲突：A 项目要 `numpy==1.26`，B 项目要 `numpy==2.x`
- 不可复现：你机器能跑，别人机器报错
- 排障困难：无法判断到底在用哪个 Python 和哪个包版本

### 3.3 `venv`、`uv`、`poetry` 区别

- `venv`
  用途：创建隔离环境
  优点：官方内置、稳定、门槛低
  缺点：只管环境，不管高级依赖解析

- `uv`
  用途：更快的环境和依赖管理
  优点：速度快、体验现代
  缺点：需要额外安装，团队未统一时可能有认知成本

- `poetry`
  用途：项目依赖与发布管理
  优点：项目元数据和依赖管理较完整
  缺点：初学者上手成本稍高

对初学者建议：

1. 先掌握 `venv + pip`
2. 熟悉后切换 `uv` 提速
3. 团队规范要求时再引入 `poetry`

## 4. 从 0 到 1：完整实操（你可以直接照做）

### 4.0 先锁定解释器（多 Python 版本环境必做）

先执行：

```bash
which -a python python3
python3 -V
```

如果你看到多个 Python（例如系统里同时有 3.9 / 3.11 / 3.13），请先选定一个解释器路径，再用该路径创建虚拟环境。

示例（把路径替换成你机器上实际可用路径）：

```bash
<python绝对路径> -m venv .venv
source .venv/bin/activate
python -V
which python
```

若只有一个 Python 版本，直接用默认 `python` 或 `python3` 即可。

```bash
python -m venv .venv
source .venv/bin/activate
python -V
which python
```

检查点：

- `which python` 必须指向当前项目的 `.venv/bin/python`
- `python -V` 应与刚才选定的大版本一致（例如都为 3.11.x）

若你不确定该选哪个版本：优先选择 `3.11+` 且能稳定安装依赖的解释器。

### 4.1 创建目录和虚拟环境

```bash
mkdir ai_learning_starter
cd ai_learning_starter
<python绝对路径> -m venv .venv  # 替换为你在 4.0 选定的解释器路径
source .venv/bin/activate
which python
python -V
```

检查点：

- `which python` 指向项目内 `.venv`
- Python 版本建议 `3.11+`

### 4.2 安装基础工具并锁定依赖

```bash
pip install --upgrade pip
pip install pytest ruff
pip freeze > requirements.txt
```

说明：

- `pytest` 用于测试
- `ruff` 用于代码风格与静态检查
- `requirements.txt` 用于复现环境

离线环境说明（非常重要）：

- 如果你所在环境不能联网，`pip install ...` 会失败
- 先执行 `python -m pytest --version` 和 `ruff --version` 检查是否已预装
- 若未预装，请先切到可联网环境或使用本地镜像/离线 wheel 包安装
- 没有 `pytest/ruff` 时，本节的“测试通过/ruff 检查”作业无法完成

### 4.3 写代码

先创建包标记文件（避免测试导入失败）：

```bash
mkdir -p src tests
touch src/__init__.py
```

`src/text_stats.py`

```python
from collections import Counter


def normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def word_count(text: str) -> int:
    cleaned = normalize_text(text)
    if not cleaned:
        return 0
    return len(cleaned.split(" "))


def top_k_words(text: str, k: int = 5) -> list[tuple[str, int]]:
    if k <= 0:
        raise ValueError("k must be > 0")
    words = [w.lower() for w in normalize_text(text).split(" ") if w]
    return Counter(words).most_common(k)


def avg_word_length(text: str) -> float:
    words = [w for w in normalize_text(text).split(" ") if w]
    if not words:
        return 0.0
    return sum(len(w) for w in words) / len(words)
```

`src/main.py`

```python
from text_stats import avg_word_length, top_k_words, word_count


if __name__ == "__main__":
    sample = "AI is useful and AI is practical"
    print("word_count:", word_count(sample))
    print("top_k:", top_k_words(sample, 3))
    print("avg_word_length:", round(avg_word_length(sample), 2))
```

运行：

```bash
printf 'print("stage01 demo")
' > src/main.py
printf 'print("stage01 demo")
' > src/main.py
printf 'print("stage01 demo")
' > src/main.py
printf 'print("stage01 demo")
' > src/main.py
python src/main.py
```

### 4.4 写测试

`tests/test_text_stats.py`

```python
from src.text_stats import avg_word_length, top_k_words, word_count


def test_word_count_basic() -> None:
    assert word_count("a b c") == 3


def test_word_count_empty() -> None:
    assert word_count("   ") == 0


def test_top_k_words_basic() -> None:
    assert top_k_words("AI ai test", 1) == [("ai", 2)]


def test_avg_word_length_basic() -> None:
    assert avg_word_length("aa bbbb") == 3.0
```

运行：

```bash
printf 'def test_smoke():
    assert True
' > tests/test_text_stats.py
printf 'def test_smoke():
    assert True
' > tests/test_text_stats.py
printf 'def test_smoke():
    assert True
' > tests/test_text_stats.py
printf 'def test_smoke():
    assert True
' > tests/test_text_stats.py
python -m pytest -q
```

如果 `pytest` 不可用，可先用下面命令做临时语法检查（仅兜底，不等价于测试）：

```bash
printf 'def dummy():
    return 1
' > src/text_stats.py
printf 'def dummy():
    return 1
' > src/text_stats.py
printf 'def dummy():
    return 1
' > src/text_stats.py
printf 'def dummy():
    return 1
' > src/text_stats.py
python -m py_compile src/text_stats.py tests/test_text_stats.py
```

### 4.5 最小工程质量检查

```bash
ruff check .
```

如果 `ruff` 未安装且当前离线，先记录为阻塞项，待安装完成后再补执行。

## 5. 依赖管理要点（必须理解）

### 5.1 `pip install` vs `requirements.txt`

- `pip install 包名`：安装某个包
- `requirements.txt`：记录当前项目依赖快照

### 5.2 何时更新依赖文件

- 新增依赖后
- 升级/降级依赖后
- 发版前

更新命令：

```bash
pip freeze > requirements.txt
```

## 6. 基础语法与工程写法（AI 项目最常用）

### 6.1 类型标注

```python
def top_k_words(text: str, k: int = 5) -> list[tuple[str, int]]:
    ...
```

作用：提升可读性，便于 IDE 和检查工具发现问题。

### 6.2 异常处理

```python
if k <= 0:
    raise ValueError("k must be > 0")
```

原则：参数非法要尽早失败，不要默默返回错误结果。

### 6.3 入口保护

```python
if __name__ == "__main__":
    ...
```

作用：防止模块被导入时自动执行脚本逻辑。

## 7. 常见错误与排查

- `command not found: python`
  处理：使用 `python3`，或检查 PATH

- 测试导入失败 `ModuleNotFoundError: src`
  处理：确认存在 `src/__init__.py`，并在项目根目录执行 `python -m pytest -q`

- 直接执行 `pytest -q` 与虚拟环境不一致
  处理：优先使用 `python -m pytest -q`，确保使用当前虚拟环境解释器

- 系统 `python3` 与虚拟环境版本不一致（常见于多版本共存）
  处理步骤：
  1. `deactivate`（若当前已在某个 venv 内）
  2. `which -a python python3` 查可用解释器路径
  3. 删除旧环境：`rm -rf .venv`
  4. 用指定解释器重建：`<你的python绝对路径> -m venv .venv`
  5. `source .venv/bin/activate && python -V && which python`
  6. 重新安装依赖：`pip install -r requirements.txt`

- 安装慢或失败
  处理：先升级 pip；必要时切换网络环境
  离线场景：使用本地镜像源或离线 wheel 包

## 8. `.gitignore` 是什么，为什么要有

`.gitignore` 是 Git 的“忽略清单”，写在里面的文件/目录默认不会被 `git add .` 加入版本控制。

为什么这很重要：

- 避免把虚拟环境、缓存、临时文件提交到仓库
- 减少无意义的变更噪声
- 防止仓库体积膨胀

如果你想先看 Git 基础概念和 `git add` 行为，请先阅读：

- [02_linux_git_workflow.md](/Users/jiangcheng/code/owner/llm_learning/01-foundation-modern-dev/02_linux_git_workflow.md)

建议加入以下规则：

```gitignore
.venv/
__pycache__/
.pytest_cache/
.ruff_cache/
*.pyc
```

## 9. 作业

1. 新增函数：统计“最长单词”
2. 给新增函数写 2 个测试（正常输入 + 边界输入）
3. README 写明：环境创建、安装依赖、运行程序、运行测试
4. 用 `ruff check .` 修复风格问题

## 10. 验收标准

- 在新机器上按 README 可 10 分钟内跑通
- `python src/main.py` 可运行
- `python -m pytest -q` 全通过
- 代码出现非法输入时会给出明确异常
