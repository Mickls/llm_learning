# Linux 与 Git 工作流

## 1. 学习目标

完成本节后，你应该能：

- 在命令行完成日常开发操作
- 理解 Linux 文件系统与权限基础
- 熟练使用 Git 完成分支开发、合并、冲突处理
- 产出干净、可追踪的提交历史

## 2. Linux 基础知识（不是背命令，而是理解）

### 2.1 文件系统核心概念

- `/`：根目录
- `~`：当前用户家目录
- `.`：当前目录
- `..`：上一级目录
- 相对路径：`./src/main.py`
- 绝对路径：`/Users/xxx/project/src/main.py`

### 2.2 权限模型

Linux 权限分三类：

- `r`：读
- `w`：写
- `x`：执行

查看：

```bash
ls -l
```

修改脚本执行权限：

```bash
touch run.sh
chmod +x run.sh
```

## 3. 高频命令的“场景化”教学

### 3.1 导航与目录管理

命令格式：

- `pwd`：无参数
- `ls -la`：`ls [选项] [路径]`
- `cd .  (replace with your project dir)`：`cd <目录路径>`
- `mkdir -p data/raw data/processed`：`mkdir -p <目录1> <目录2> ...`

```bash
pwd
ls -la
cd .  (replace with your project dir)
mkdir -p data/raw data/processed
```

每个命令的作用与预期结果：

- `pwd`
  作用：显示当前所在目录的绝对路径
  预期结果：输出一行路径，例如 `/Users/xxx/project`

- `ls -la`
  作用：列出目录内容（含隐藏文件和详细信息）
  预期结果：能看到类似 `.gitignore` 这类隐藏文件

- `cd .  (replace with your project dir)`
  作用：切换到目标目录
  预期结果：再次运行 `pwd`，路径变成目标目录

- `mkdir -p data/raw data/processed`
  作用：创建多级目录；已存在也不会报错
  预期结果：`ls data` 可看到 `raw` 和 `processed`

### 3.2 文件查看与搜索

命令格式：

- `cat <文件路径>`
- `less <文件路径>`
- `rg <关键词> [路径]`
- `find <起始目录> -name "<文件名模式>"`

```bash
touch README.md
cat README.md
less README.md
rg "TODO"
find . -name "*.md"
```

每个命令的作用与预期结果：

- `cat README.md`
  作用：一次性打印文件全文到终端
  预期结果：终端看到 README 全文；短文件适用

- `less README.md`
  作用：分页查看长文件
  预期结果：进入分页界面，可用方向键翻页，按 `q` 退出

- `rg "TODO"`
  作用：递归搜索包含 `TODO` 的行
  预期结果：输出 `文件路径:行号:匹配内容`

- `find . -name "*.md"`
  作用：从当前目录递归查找所有 `.md` 文件
  预期结果：输出一组 markdown 文件路径

补充：

- `rg` 比 `grep` 更快，适合代码库检索

### 3.3 进程与资源查看

命令格式：

- `ps aux | rg python`
- `top`

```bash
ps aux | rg python
top
```

每个命令的作用与预期结果：

- `ps aux | rg python`
  作用：先列出全部进程，再过滤包含 `python` 的行
  预期结果：能看到 python 进程及其 PID（进程号）

- `top`
  作用：实时查看系统 CPU/内存与进程占用
  预期结果：进入动态监控界面，按 `q` 退出

典型场景：训练脚本卡住时定位进程和资源占用。

### 3.4 重定向与管道（必须会）

命令格式：

- `<命令> > <文件>`
- `<命令1> | <命令2>`

```bash
printf 'print("stage01 demo")
' > src/main.py
printf 'print("stage01 demo")
' > src/main.py
printf 'print("stage01 demo")
' > src/main.py
printf 'print("stage01 demo")
' > src/main.py
python src/main.py > output.txt
cat output.txt | rg "word_count"
```

每个命令的作用与预期结果：

- `python src/main.py > output.txt`
  作用：把程序输出写到 `output.txt`（覆盖写）
  预期结果：终端不再显示输出，`cat output.txt` 可看到内容

- `cat output.txt | rg "word_count"`
  作用：从输出文件中过滤包含 `word_count` 的行
  预期结果：终端只显示命中的那一行

符号说明：

- `>`：把标准输出写入文件（覆盖）
- `|`：把前一个命令的输出传给后一个命令

## 4. Git 基础知识（从底层对象理解工作流）

### 4.1 Git 四个区域

- 工作区（Working Tree）：你正在改的文件
- 暂存区（Index）：准备提交的变更
- 本地仓库（Local Repository）：commit 历史
- 远程仓库（Remote）：团队同步来源

### 4.2 三个常用状态命令

```bash
git status
git diff
git log --oneline --graph --decorate -20
```

作用与预期结果：

- `git status`
  作用：查看当前分支、暂存状态、未跟踪文件
  预期结果：看到 `Changes not staged` / `Changes to be committed` 等提示

- `git diff`
  作用：查看“工作区 vs 暂存区”差异
  预期结果：看到按行展示的改动内容（`+` 新增，`-` 删除）

- `git log --oneline --graph --decorate -20`
  作用：查看最近 20 条提交的简洁图形历史
  预期结果：看到分支指针和提交图，便于理解分支走向

## 5. 标准分支开发流程

### 5.0 先确认主分支名（main/master 兼容）

不同机器或旧仓库的主分支可能是 `main` 或 `master`，先检查再执行后续命令：

```bash
git branch --show-current
git branch
```

判断规则：

- 看到 `main`：后续文档里的主分支命令使用 `main`
- 没有 `main` 但有 `master`：把文档里的 `main` 全部替换为 `master`

如果仓库已配置远程，也可查看远程默认分支：

```bash
git remote show origin | rg "HEAD branch"
```

### 5.1 初始化与首提

先创建最小 `.gitignore`（务必在第一次 `git add .` 之前）：

```bash
cat > .gitignore << 'EOF'
.venv/
__pycache__/
.pytest_cache/
.ruff_cache/
*.pyc
EOF
```

再执行首提：

```bash
git init
git add .
git commit -m "chore: init project"
```

每条命令的作用与预期结果：

- `git init`
  作用：在当前目录初始化 Git 仓库
  预期结果：出现 `.git/` 目录

- `git add .`
  作用：把当前目录变更加入暂存区
  预期结果：`git status` 中文件显示为 `Changes to be committed`，且不包含 `__pycache__`、`.venv`

- `git commit -m "chore: init project"`
  作用：把暂存区内容提交到本地仓库
  预期结果：生成新的 commit id，`git log --oneline -1` 可查看

如果你已经误提交了 `__pycache__`，修复方式：

```bash
git rm -r --cached __pycache__ */__pycache__
git add .gitignore
git commit -m "chore: stop tracking cache files"
```

### 5.2 功能开发

```bash
git switch -c feature/text-stats
# 改代码
git add src/text_stats.py tests/test_text_stats.py
git commit -m "feat: add avg_word_length"
```

衔接提醒（与上一小节联动）：

- 如果你在上一小节已经把这些文件提交过，这里会出现“nothing to commit”
- 处理方法：先改任意一个文件（例如 README 增加一行），再执行 `git add` 和 `git commit`

每条命令的作用与预期结果：

- `git switch -c feature/text-stats`
  作用：创建并切换到新分支
  预期结果：`git branch --show-current` 输出 `feature/text-stats`

- `git add src/text_stats.py tests/test_text_stats.py`
  作用：只暂存与本次功能相关的文件
  预期结果：`git status` 显示这两个文件在暂存区

- `git commit -m "feat: add avg_word_length"`
  作用：提交本次功能改动
  预期结果：日志里出现一条 `feat:` 提交

### 5.3 合并回主分支

```bash
git switch <主分支名>  # main 或 master
git merge feature/text-stats
```

每条命令的作用与预期结果：

- `git switch <主分支名>`
  作用：切回主分支
  预期结果：`git branch --show-current` 输出你仓库的主分支名（`main` 或 `master`）

- `git merge feature/text-stats`
  作用：把功能分支改动合并到主分支
  预期结果：无冲突时合并成功；有冲突时 Git 会提示冲突文件

## 6. `merge` 与 `rebase` 的实际区别

- `merge`
  作用：保留真实分叉历史
  适合：初学者、协作稳定性优先

- `rebase`
  作用：重放提交，历史更线性
  适合：个人分支整理历史后再合并

注意：不要对已共享给团队的公共分支随意 rebase。

## 7. 冲突处理完整演练

### 7.1 制造冲突

```bash
git switch <主分支名>  # main 或 master
echo "line-main-v1" > demo.txt
git add demo.txt && git commit -m "main: add demo"

git switch -c feature/conflict-demo
echo "line-feature-v1" > demo.txt
git add demo.txt && git commit -m "feat: change demo"

git switch <主分支名>
echo "line-main-v2" > demo.txt
git add demo.txt && git commit -m "main: update demo"

git switch feature/conflict-demo
git merge <主分支名>
```

你应看到的结果：

- 最后一步 `git merge <主分支名>` 可能出现 `CONFLICT (content)` 提示
- `git status` 会显示 `both modified: demo.txt`
- `demo.txt` 内出现 `<<<<<<<`, `=======`, `>>>>>>>` 标记

### 7.2 解决冲突

你会在 `demo.txt` 看到冲突标记，手工改成你想保留的最终内容，然后：

```bash
git add demo.txt
git commit -m "fix: resolve conflict in demo.txt"
```

你应看到的结果：

- `git add demo.txt` 后，`git status` 不再显示该文件处于冲突状态
- `git commit ...` 后，冲突解决提交写入历史，`git log --oneline -3` 可看到

## 8. 提交规范（强烈建议）

提交标题模板：

- `feat: ...`
- `fix: ...`
- `docs: ...`
- `refactor: ...`
- `test: ...`
- `chore: ...`

每次 commit 建议只做一类修改，不要“功能+重构+格式化”混在一起。

### 8.1 “至少 5 条提交”推荐拆分模板

可直接复用下面序列（适合本阶段作业）：

1. `chore: init project skeleton`
2. `feat: implement text_stats core functions`
3. `test: add unit tests for text_stats`
4. `feat: add data cleaning pipeline and report`
5. `docs: add experiment tracker and retrospective`

每条提交建议对应文件范围：

1. 项目结构与基础文件：`README.md`、`requirements.txt`、`.gitignore`、`src/__init__.py`
2. 功能实现：`src/*.py`
3. 测试：`tests/*.py`
4. 数据处理：`clean_data.py`、`data_report.md`、`data_clean.csv`
5. 复盘文档：`experiment-tracker.md`、`retrospective.md`

## 9. 常见错误与排查

- 在主分支（`main/master`）上直接改并提交
  处理：新功能统一 `git switch -c feature/...`

- `git add .` 把不该提交的文件加进去了
  处理：`git restore --staged <file>` 取消暂存

- 拉取后冲突很多
  处理：小步提交、频繁同步、减少超大分支

- commit 信息含糊（如 `update`）
  处理：写清“做了什么、为什么做”

## 10. 作业

1. 从主分支（`main` 或 `master`）切一个 `feature/git-practice` 分支，完成一次小功能开发
2. 人工制造并解决一次冲突
3. 输出 `git log --oneline --graph -15`
4. 写 300 字复盘：这次冲突根因是什么，如何避免

作业通过判定：

- 第 1 条必须出现至少 1 条新 commit（不能是空提交）
- 第 2 条必须在日志里看到一条“冲突解决提交”

## 11. 验收标准

- 你能解释工作区、暂存区、本地仓库区别
- 你能独立完成一次分支开发 + 合并
- 你能处理基础冲突，不依赖 GUI 工具
