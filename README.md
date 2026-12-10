# 联邦学习复现项目（reproduction）
#由workbuddy撰写

一个**从零手写**的联邦学习复现实验：用最简单的全连接网络在 MNIST 上跑通 **FedAvg / FedProx**，并把「本地训练 → 参数上传 → 加权聚合 → 早停 → 独立测试集评测」的完整链路做成可复现脚本。

项目不依赖 PyTorch 等高层框架：网络层、损失函数、优化器、聚合策略全部由 NumPy / CuPy 数组直接实现，参数与梯度的引用关系清晰可见，适合用来学习联邦学习的底层机制，也适合作为论文实验的基线代码。

---

## 目录

- [1. 项目简介](#1-项目简介)
- [2. 核心特性](#2-核心特性)
- [3. 快速开始](#3-快速开始)
- [4. 项目结构（结合 .gitignore）](#4-项目结构结合-gitignore)
- [5. 配置说明](#5-配置说明)
- [6. 模块地图](#6-模块地图)
- [7. 算法与数据流](#7-算法与数据流)
- [8. 评测协议](#8-评测协议)
- [9. 文档索引](#9-文档索引)
- [10. 常见问题](#10-常见问题)

---

## 1. 项目简介

| 项目 | 内容 |
|---|---|
| 任务 | MNIST 手写数字分类（10 类） |
| 模型 | 两层全连接网络 `784 → 50 → 10`，输出层接 Softmax + 交叉熵 |
| 联邦算法 | FedAvg（按客户端样本数加权）+ FedProx（近端项抑制客户端漂移） |
| 数据异构 | 按「类别排除」为每个客户端构造 Non-IID 数据子集 |
| 计算后端 | NumPy（CPU）/ CuPy（GPU），由配置自动选择，无 GPU 时自动回退 |
| Python | 3.14（见 `.python-version`，`pyproject.toml` 要求 `>=3.14`） |
| 依赖管理 | uv（有 `uv.lock` 锁文件）或 pip |

「Non-IID」是联邦学习的核心难点：每个客户端的数据并非均匀采样自全局，而是带有自己的偏好（例如某客户端从没见过数字 3）。本项目通过 `load_mnist_excluding` 按类别剔除样本来人工制造这种差异。

---

## 2. 核心特性

- **手写基础组件**：Affine 层、SoftmaxWithLoss、交叉熵、Sigmoid/ReLU/Softmax、SGD/Momentum/AdaGrad/RMSprop/Adam，全部可读可改。
- **引用共享设计**：层持有参数数组，模型用 `extend` 扁平化暴露 `params/grads`，优化器原地更新——整条「Trainer → Model → Layer」链路不靠拷贝，靠引用。
- **FedProx 正确落地**：近端项 `μ·(w − w_global)` 在**优化器更新之前**叠加到梯度上，`μ=0` 即退化为普通 FedAvg，便于做对照实验。
- **上传阈值**：参数变化量 `Δ` 小于阈值时本轮不上传（见 `upload_delta_threshold`），聚合分母只算实际上传者。
- **规范评测**：训练用 60000 池，早停用官方 t10k 切出的 2000 张，最终测试用 t10k 剩余 8000 张，**三者零重叠**；输出 Accuracy、每类 F1、宏平均 F1、混淆矩阵。
- **可移植缓存**：参数落盘时自动 `cupy → numpy`，读取时再转回当前后端，缓存文件在任何环境都能打开。

---

## 3. 快速开始

### 3.1 安装依赖

```bash
# 推荐：uv 按锁文件精确安装（生成 .venv）
uv sync

# 或使用 pip
python -m pip install -e .
```

主要依赖：`cupy>=14.2.0`（GPU 后端，可缺省）、`numpy>=2.5.5`、`matplotlib>=3.11.2`、`pillow>=13.0.0`。

### 3.2 运行评测（主入口）

```bash
# Git Bash / Linux / macOS
PYTHONPATH=. .venv/Scripts/python.exe script/evaluate.py

# PowerShell（环境变量写法不同）
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe script\evaluate.py
```

> **为什么必须带 `PYTHONPATH=.`**：`script/evaluate.py` 以 `src.*` 和 `cache.*` 绝对导入，需要从项目根目录运行并把根目录加入模块搜索路径，否则会报 `No module named 'src'` / `No module named 'cache'`。

脚本会：
1. 首次自动下载并缓存 MNIST（约几分钟，之后读本地缓存，秒级）；
2. 跑联邦训练并按验证集早停，把最佳参数存入 `cache/pkl/simple_model.pkl`；
3. 在 8000 张独立测试集上评测一次，打印并返回一个指标字典。

已有缓存时直接评测；想强制重训，把入口处的 `evaluate()` 改为 `evaluate(retrain=True)`。

### 3.3 其他可直接运行的文件

```bash
# 数据加载演示（下载、显示首图、随机网络推理 accuracy≈10%）
PYTHONPATH=. .venv/Scripts/python.exe src/data/mnist/mnist_download_and_load.py all

# 类别排除演示（排除 3 和 8，打印各子集类别分布）
PYTHONPATH=. .venv/Scripts/python.exe src/data/mnist/mnist_excluding.py
```

---

## 4. 项目结构（结合 .gitignore）

```text
reproduction/
├── .gitignore              # 版本控制规则（详见下表）
├── .python-version         # 3.14，声明 Python 版本  [入库]
├── pyproject.toml          # 依赖 + 全部实验配置      [入库]
├── uv.lock                 # 依赖锁文件，保证可复现   [入库]
├── README.md               # 本文件                  [入库]
├── main.py                 # 占位示例（打印 Hello）  [入库]
│
├── src/                    # 全部源码                [入库]
│   ├── config/             # 配置读取、GPU/CPU 后端选择
│   ├── data/mnist/         # MNIST 下载/解析、类别过滤
│   │   └── mnist_data/     # 运行时下载的数据缓存    [忽略]
│   ├── common/             # 采样、Non-IID 数据生成
│   ├── fed_sys/            # 服务器/客户端、联邦调度与聚合
│   └── model/              # 模型、训练器、基础层/损失/优化器
│
├── script/
│   └── evaluate.py         # 评测总入口              [入库]
│
├── cache/
│   ├── param_cache.py      # 参数缓存工具源码        [入库]
│   └── pkl/                # 运行时生成的 .pkl 快照  [忽略]
│
├── docs/                   # 7 篇讲解文档            [忽略，仅本地]
├── .venv/                  # 虚拟环境                [忽略]
├── .workbuddy/             # 助手会话/记忆数据       [忽略]
└── .idea/ / .screenshots/  # 编辑器配置/调试截图     [忽略]
```

### 入库 vs 忽略对照表

`.gitignore` 的核心思想是：**源码与配置入库，运行时生成物和个人配置忽略**。被忽略的文件仍在本地磁盘，只是不进入版本库。

| 类别 | 路径 | 原因 |
|---|---|---|
| ✅ 入库 | `pyproject.toml`、`uv.lock`、`.python-version` | 环境可复现的关键 |
| ✅ 入库 | `src/**/*.py`、`script/evaluate.py` | 项目源码与实验脚本 |
| ✅ 入库 | `cache/param_cache.py` | 缓存工具的**源码**，需要保留 |
| ✅ 入库 | `main.py`、`README.md` | 项目说明与入口 |
| ⛔ 忽略 | `__pycache__/`、`*.py[cod]`、`*.egg-info/` | 编译产物，随时可重生 |
| ⛔ 忽略 | `.venv/`、`venv/`、`env/` | 虚拟环境，体积大且平台相关 |
| ⛔ 忽略 | `src/data/mnist/mnist_data/` | 首次运行自动下载的数据集 |
| ⛔ 忽略 | `cache/pkl/` | 训练/评测生成的参数快照（注意与上面的源码区分） |
| ⛔ 忽略 | `docs/` | 按要求不纳入版本控制，本地可正常查看 |
| ⛔ 忽略 | `.idea/`、`.vscode/`、`*.swp`、`*~` | 编辑器个人偏好 |
| ⛔ 忽略 | `.screenshots/` | 调试截图临时目录 |
| ⛔ 忽略 | `.pytest_cache/`、`.mypy_cache/`、`.ruff_cache/`、`.coverage`、`htmlcov/` | 测试与覆盖率缓存 |
| ⛔ 忽略 | `.workbuddy/` | 助手会话数据，非项目源码 |
| ⛔ 忽略 | `.DS_Store`、`Thumbs.db`、`desktop.ini` | 操作系统生成文件 |

> 维护提示：`.gitignore` **不支持行尾注释**（`docs/  # 忽略文档` 会把 `#` 当作规则的一部分）。本项目的写法是「注释独占一行，规则独占一行」，新增规则时请沿用。

---

## 5. 配置说明

所有可调参数集中在 `pyproject.toml`，`src/config/load_toml.py` 按节名读取。

| 配置节 | 键 | 默认值 | 作用 |
|---|---|---|---|
| `[GPU]` | `use_GPU` | `true` | 优先用 CuPy；检测不到 GPU/CuPy 时自动回退 NumPy |
| `[MNIST]` | `batch_size` | `32` | 客户端本地训练每批样本数 |
| `[organization]` | `punish` | `0.01` | FedProx 近端项强度 μ；设为 `0` 即纯 FedAvg |
| `[organization]` | `upload_delta_threshold` | `1.8` | 参数偏差 Δ 小于该值则不上传；设为 `0` 关闭该机制 |
| `[training]` | `patience` | `5` | 验证损失连续多少轮没改善就早停 |
| `[training]` | `min_delta` | `0.001` | 小于该幅度的改善不算「改善」 |
| `[training]` | `monitor` | `val_loss` | 监控指标名（当前实现按 `val_loss`） |
| `[training]` | `max_rounds` | `30` | 通信轮数上限，防止循环不退出 |
| `[training]` | `val_ratio` | `0.2` | 从 t10k 切 20%（2000 张）做验证，其余 8000 做测试 |
| `[training]` | `seed` | `0` | 验证/测试切分的随机种子，保证可复现 |
| `[training]` | `cache_name` | `simple_model.pkl` | 最佳参数快照文件名 |
| `[training]` | `eval_batch_size` | `256` | 评测时每批样本数 |

做 FedAvg / FedProx 对照实验时，只需把 `punish` 改成 `0` 再跑一次，其余配置不动。

---

## 6. 模块地图

| 路径 | 职责 |
|---|---|
| `src/config/load_toml.py` | 读取 `pyproject.toml` 中指定配置节 |
| `src/config/choose_proc.py` | 选择数组后端 `PROC`（cupy / numpy） |
| `src/data/mnist/mnist_download_and_load.py` | MNIST 下载、解析、pickle 缓存；唯一入口 `load_mnist()` |
| `src/data/mnist/mnist_excluding.py` | 按类别过滤样本，切分训练集/验证集；可选过滤后测试集 |
| `src/common/Non_LLD_simulate.py` | 为各客户端生成 Non-IID 数据子集 |
| `src/common/sampling.py` | 有放回 / 无放回采样 |
| `src/fed_sys/organization.py` | `CommunicateManager`：联邦调度中枢，含 FedAvg 加权聚合 |
| `src/fed_sys/member.py` | `Server` / `Client`：参数快照与下发、偏差计算、裁剪、加噪 |
| `src/model/simple_model.py` | `SimpleModel`（训练用，含损失层）/ `Evaluation_model`（评测用，仅输出得分） |
| `src/model/train/trainer.py` | `Trainer`：epoch/batch 循环，FedProx 近端项在此叠加 |
| `src/model/basis/layers.py` | Affine、SoftmaxWithLoss 等网络层 |
| `src/model/basis/loss_function.py` | 交叉熵等损失函数 |
| `src/model/basis/activation_function.py` | sigmoid、ReLU、softmax 等激活函数 |
| `src/model/basis/optimizer.py` | SGD、Momentum、AdaGrad、RMSprop、Adam |
| `cache/param_cache.py` | 参数 pkl 缓存：保存时 cupy→numpy，读取时转回当前后端 |
| `script/evaluate.py` | `Evaluator`：训练 + 早停 + 测试集指标输出 |

---

## 7. 算法与数据流

### 一轮联邦通信（`CommunicateManager.communicate()`）

```text
服务器快照全局参数
      │
      ├─ 随机选 30% 客户端参与
      │
      ├─ 每个参与者：
      │     载入全局快照 → 本地训练 2 个 epoch
      │     （Trainer 在每个 batch 更新前叠加 μ·(w − w_global)）
      │     → 计算偏差 Δ，小于阈值则本轮不上传
      │
      └─ FedAvg：按上传者的样本数加权聚合 → 更新服务器参数
```

几个关键设计：

- **每轮从全局快照出发**，不沿用客户端上一轮的本地参数，否则参数会层层漂移，近端项失去意义。
- **权重按样本数计算**，分母只算实际上传者，保证权重和严格为 1；参数与其样本数打包传递，严格对齐。
- **上传时用参数副本**（`p.copy()`），避免 `uploaded` 持有客户端模型的活引用而在下一轮被原地改写。

### 本地训练的三步循环（`Trainer.fit()`）

每个 batch 依次执行：`forward` 算损失 → `backward` 写梯度 → `optimizer.update` 原地改参数。FedProx 的近端项在 `update` 之前叠加到梯度上，因此天然兼容所有优化器。

---

## 8. 评测协议

评测部分遵循一条原则：**训练集学、验证集早停、测试集只评一次**。

| 用途 | 数据来源 | 规模 | 说明 |
|---|---|---|---|
| 客户端训练 | 60000 训练池 | 按类别切给各客户端 | Non-IID，与测试集完全独立 |
| 早停验证 | 官方 t10k 的 20% | 2000 张 | 与训练数据零重叠，只看损失 |
| 最终评测 | 官方 t10k 的 80% | 8000 张 | 训练结束后只评一次 |

`Evaluator.evaluate()` 返回：

| 字段 | 含义 |
|---|---|
| `accuracy` | Top-1 准确率 |
| `macro_f1` | 宏平均 F1 |
| `per_class_f1` | 每个类别的 F1（Non-IID 下必看，能发现某些类从没学好） |
| `confusion_matrix` | 10×10 混淆矩阵 |
| `support` | 每类样本数 |

复现实验建议固定 `seed` 并跑 3~5 次，报告「均值 ± 标准差」；做算法对比时保持 `seed` 与客户端划分一致，只改 `punish`。

> 背景说明：早期版本曾把 60000 训练池切出的验证集用于早停，实测其中 **93.8%** 的样本是客户端训练时见过的，导致分数虚高；同时评测模型存在接口错配、指标缺失等问题。这些都已在当前版本修复，详细的前后对比见本地 `docs/评测部分修改前后对比与错误逻辑详解.md`。

---

## 9. 文档索引

以下 7 篇文档位于 `docs/`，按 `.gitignore` 规则**不纳入版本控制**，但本地可直接打开阅读：

| 文档 | 内容 |
|---|---|
| `联邦学习入门课程通俗详解_全文Markdown.md` | 联邦学习概念的通俗讲解 |
| `联邦学习项目修改与功能实现全解.md` | 项目整体修改与功能实现梳理 |
| `模型损失标准与防过拟合指南.md` | 损失口径、过拟合与早停的设计依据 |
| `训练参数缓存保存指南.md` | pkl 缓存工具的使用说明 |
| `mnist_excluding_usage.md` | 类别过滤与数据切分的使用说明 |
| `评测部分问题诊断与评测方案指南.md` | 评测链路的问题诊断与推荐方案 |
| `评测部分修改前后对比与错误逻辑详解.md` | 每个错误「原来怎么错 → 改成什么 → 差距多大」的逐条对比 |

---

## 10. 常见问题

**Q：直接 `python script/evaluate.py` 报 `No module named 'src'`？**
A：从项目根目录运行，并加 `PYTHONPATH=.`（PowerShell 用 `$env:PYTHONPATH="."`）。

**Q：没有 GPU 能跑吗？**
A：能。`choose_proc.PROC` 会先尝试 CuPy，失败自动回退 NumPy；直接在 `[GPU]` 里设 `use_GPU=false` 也可。CPU 下训练会慢一些。

**Q：需要手动下载 MNIST 吗？**
A：不需要。首次调用 `load_mnist()` 会自动下载 4 个 gz 文件并解析成 `mnist.pkl`，缓存在 `src/data/mnist/mnist_data/`（该目录已被 git 忽略，删除后下次会自动重新下载）。

**Q：缓存的 pkl 能删吗？**
A：能。`cache/pkl/*.pkl` 是生成物，删掉后下次运行会重新训练并保存；想强制重训用 `evaluate(retrain=True)`。

**Q：为什么 `docs/` 在 Git 里看不到？**
A：`.gitignore` 按要求忽略了整个 `docs/` 目录，文件仍在本地磁盘，只是不提交。若要把文档纳入版本控制，需先删除该忽略规则，再 `git add docs/`。

**Q：FedAvg 和 FedProx 怎么切换？**
A：改 `pyproject.toml` 的 `[organization] punish`：`0` 为 FedAvg，`0.01`（默认）为 FedProx，数值越大越向全局参数靠拢。
