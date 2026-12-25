<h2 align="center"><strong>Actor-Critic Model Predictive Control</strong></h2>
<h3 align="center">Differentiable Optimization meets Reinforcement Learning for Agile Flight</h3>

<p align="center">
  <img src="img/acmpc_structure.png" alt="ACMPC Architecture" width="550"><br>
  <a href="https://rpg.ifi.uzh.ch/docs/TRO25_ACMPC_Romero.pdf"><strong>📄 Paper (PDF)</strong></a> •
  <a href="https://www.youtube.com/watch?v=_qekrF4Emzg"><strong>🎥 Video</strong></a>
</p>

* 原仓库链接：https://github.com/uzh-rpg/acmpc_public
* 本仓库为对原论文的复现实验代码，作为学习使用

## 项目结构

### 主仓库源码

| 文件 | 作用 |
| --- | --- |
| `diff_mpc_drones/drone.py` | 四旋翼动力学模型 `DroneDx` 与四元数/雅可比工具函数。`forward` / `forward_CTBR` 实现离散动力学（CTBR：总推力 + 三轴体角速度）；`grad_input` 返回离散化雅可比 `R = ∂x'/∂x`、`S = ∂x'/∂u`，供可微 iLQR 使用；`get_true_obj` 给出目标姿态的二次代价权重。状态 10 维 `[p(3), q(4), v(3)]`，控制 4 维 `[推力, ωx, ωy, ωz]`，`dt=0.02s`、`mass=0.752kg`、`thrust_max=8.5N/电机`、`omega_max=[10,10,4]`；用 `torch.func.vmap` 批量计算雅可比，文件末尾 `__main__` 为轨迹渲染调试代码。 |
| `diff_mpc_drones/il_env.py` | MPC 环境包装器 `IL_Env`。`__init__` 建立真实动力学 `DroneDx`、设定 `GradMethods.ANALYTIC` 与预测时域 `mpc_T`；`mpc(dx, xinit, Q, p, ...)` 按推力与角速度上下界构造盒约束，调用 `mpc.mpc.MPC` 求解带二次代价的轨迹优化，返回 `(x_mpc, u_mpc)`。 |
| `training_modules/mlp_mpc_policy.py` | ACMPC 核心策略：`CustomNetwork` + `MlpMpcPolicy(ActorCriticPolicy)`。策略头输出 `28·T` 维 sigmoid 向量，解码为每步二次代价的 `Q_t`（对角）与 `p_t`，按 1024 分块送入 `IL_Env.mpc` 求解，以 `u_prev` 热启动；取首步控制量归一化后作为动作，`value_net` 提供 critic 特征。预测时域由环境变量 `ACMPC_T` 决定。 |
| `training_modules/mlp_only_policy.py` | 消融对照基线 `CustomNetworkMlp` + `MlpOnlyPolicy`：不含可微 MPC，纯 MLP + 标准高斯分布（`distr_identity=False`）输出动作。 |
| `check_modules.py` | 只读环境自检脚本：依次检查关键包导入、`DroneDx` 维度与物理常量、两个策略类导入，以及 fork 版 `BasePolicy.predict` 是否含 `drone_state` 参数（默认 `ACMPC_T=2`）。 |

### 外部依赖子模块（见 `.gitmodules`）

| 路径 | 作用 |
| --- | --- |
| `mpc.pytorch/` | `locuslab/mpc.pytorch` 可微盒约束 iLQR 求解器。`mpc/mpc.py` 定义 `MPC`、`GradMethods`、`QuadCost = namedtuple('QuadCost', 'C c')`；`mpc/lqr_step.py` 实现单步 LQR 与可微反向传播；`mpc/pnqp.py` 求解盒约束 QP；`mpc/dynamics.py` 提供 `NNDynamics` 等动力学接口；`mpc/util.py`、`mpc/torch_numdiff.py` 提供批处理张量与数值微分工具。 |
| `stable-baselines3/` | `uzh-rpg/stable-baselines3-acmpc`（SB3 1.7.0a1 fork）。相比官方版增加 `distr_identity` 参数（跳过动作分布线性层，使 MPC 输出直接成为动作）和 `BasePolicy.predict(..., drone_state)`（把无人机真值状态传入策略）。**必须使用此 fork**，官方 PyPI 版不兼容。 |

## 工作方式

1. 仿真环境提供观测 `features` 和无人机状态 `states`（取前 10 维 `[p, q, v]`）。
2. `CustomNetwork.policy_net`（3 层 512 宽 GELU MLP）输出 `28·T` 维 sigmoid 向量，解码为时域 `T` 内每步二次代价的 `Q_t`、`p_t`（位置/姿态/速度/角速度/推力项）。
3. `IL_Env.mpc` 以 `DroneDx` 为动力学、`QuadCost(Q, p)` 为阶段代价，并施加推力与角速度上下界，调用可微 iLQR（解析雅可比来自 `DroneDx.grad_input`）求解：

   $$\min_{\{x_t,u_t\}} \sum_t \tfrac{1}{2}\tau_t^\top Q_t \tau_t + p_t^\top \tau_t \quad \text{s.t. } x_{t+1}=f(x_t,u_t),\ u_{\min}\le u_t\le u_{\max}$$

   策略前向使用 `lqr_iter_override=1` 并以 `u_prev` 热启动，满足实时控制需求。
4. 取最优控制序列首步 `u_0`，按 `normalization_max=8.5`、`force_mean/std`、`omega_max=[10,10,4]` 归一化后交给 SB3；由于 `distr_identity=True`，该动作不再经过额外随机映射，直接由 PPO 执行。反向传播穿过 iLQR 与动力学雅可比，端到端训练策略与 critic（critic 学到的 value 函数与 MPC 代价函数的关系见论文分析）。
5. `MlpOnlyPolicy` 跳过第 2–3 步，用普通 MLP + 高斯分布输出动作，供消融对比。

## 复现步骤汇总

按实际复现进度逐段记录，每完成一步、遇到问题再补充。

### 1. 克隆仓库（含子模块）

```bash
git clone --recurse-submodules https://github.com/uzh-rpg/acmpc_public.git
# 之前已经普通克隆过、子模块目录为空时，在仓库根目录补一条：
git submodule update --init --recursive
```

`mpc.pytorch` 与 `stable-baselines3` 是子模块，普通 `git clone` 不会拉内容，两个目录会是空的。

### 2. 配置 conda 环境（WSL2，Python 3.11）

已经将本机正常运行的环境导出为requirements.txt，可以使用`pip install -r requirements.txt`安装，但注意要先进行修改gym的操作

```bash
conda create -n acmpc python=3.11 -y
conda activate acmpc
python -m pip install --upgrade pip

# 核心依赖一次装齐；tensorboard 不能省，训练脚本会传 tensorboard_log
python -m pip install "setuptools>=77.0.3" \
  "numpy>=1.26.4,<2" "scipy>=1.11,<1.18" "pandas>=1.5,<3" \
  "matplotlib>=3.5,<4" "cloudpickle>=1.2,<4" \
  "importlib-metadata~=4.13" "tensorboard>=2.9.1,<3" "setproctitle>=1.3"
python -m pip install "torch>=2.3,<3"

# gym 0.21 只有源码包，setup.py 里 opencv-python>=3. 是非法版本号，先修补再装
mkdir -p /tmp/gym021_src
curl -L -o /tmp/gym021_src/gym-0.21.0.tar.gz \
  https://files.pythonhosted.org/packages/4b/48/920cea66177b865663fde5a9390a59de0ef3b642ad98106ac1d8717d7005/gym-0.21.0.tar.gz
tar -xzf /tmp/gym021_src/gym-0.21.0.tar.gz -C /tmp/gym021_src
sed -i 's/opencv-python>=3\./opencv-python>=3.0/g' /tmp/gym021_src/gym-0.21.0/setup.py
python -m pip install /tmp/gym021_src/gym-0.21.0

# 两个子模块作为本地可编辑包安装；依赖已装齐，加 --no-deps 防止 pip 重新解析依赖
python -m pip install --no-deps -e ./mpc.pytorch
python -m pip install --no-deps -e ./stable-baselines3
python -m pip check
```

配置过程中踩到的问题：

| 问题 | 原因 | 处理 |
| --- | --- | --- |
| `No matching distribution found for gym==0.27.2` | PyPI 上 gym 最高只到 0.26.2；子模块 `stable-baselines3` 锁定的是 fork 1.7.0a1，其 `setup.py` 要 `gym==0.21` | 按上面装 gym 0.21 |
| `torch 2.16.0 requires setuptools>=77.0.3, but you have setuptools 65.5.0` | 旧方案为绕过 gym 0.21 的 `extras_require` 错误而降级 setuptools，与新版 torch 冲突 | 不降级；改为修补 gym 源码 `opencv-python>=3.` → `opencv-python>=3.0` 后安装 |
| 装 `stable-baselines3` 时 numpy 被升到 2.4.6，`mpc 0.0.4 requires numpy<2,>=1` | 环境里未装 pandas，pip 自动装了 pandas 3.1.2，而 pandas 3.x 要 `numpy>=2` | 预装 `numpy>=1.26.4,<2` 与 `pandas>=1.5,<3`；装子模块加 `--no-deps` |
| 终端 `import mpc` 成功，但编辑器提示「无法解析导入」 | setuptools 动态可编辑安装的导入钩子不被 Pylance 静态扫描 | 解释器选 WSL 的 `acmpc`；仍提示时在 `.vscode/settings.json` 的 `python.analysis.extraPaths` 加 `${workspaceFolder}`、`${workspaceFolder}/mpc.pytorch`、`${workspaceFolder}/stable-baselines3` |

### 3. 环境自检

```bash
python check_modules.py
```

预期：`torch / mpc / gym / stable_baselines3` 均 import OK，`dx.n_state = 10`、`dx.n_ctrl = 4`、`mass = 0.752`、`dt = 0.02`、`thrust_max = 8.5`，两个策略类可导入，`BasePolicy.predict params` 含 `drone_state`（确认装的是 fork 版）。

### 4. 为跑通复现对原仓库代码的修改

只改了两处导入，修改前都会直接报错：

1. `diff_mpc_drones/il_env.py`：原代码把仓库根目录加入 `sys.path`，下一行却写 `import drone`；`drone.py` 在 `diff_mpc_drones/` 内，必然 `ModuleNotFoundError`。改为：
   ```python
   from diff_mpc_drones import drone
   ```
2. `training_modules/mlp_mpc_policy.py`：原文件头 `DRONE_PATH = "<YOUR_ACMPC_FOLDER>/diff_mpc_drones/"` 是占位符，且 `sys.path.append` 后直接 `import drone` / `import il_env`。改为：
   ```python
   import os

   from diff_mpc_drones import drone, il_env
   ```
   `ACMPC_T` 环境变量仍需在 import 策略前设置（脚本里用 `os.environ.setdefault("ACMPC_T", "2")`）。

其余仓库源码未改。

### 5. 复现代码 `acmpc_repro/` 与整体运行逻辑

论文的公开仓库只给了动力学、可微 MPC 层和两个策略类，训练环境、奖励、训练循环均未公开；`acmpc_repro/` 是按论文补上的部分。所有可调参数都写在脚本顶部的常量里，实验时直接改文件开头对应的几行。

| 文件 | 作用 |
| --- | --- |
| `acmpc_repro/gate_racing_env.py` | 按论文 §IV 写的穿门竞速环境 `GateRacingEnv`（gym 0.21 接口）：状态 10 维 `[p, q, v]`、动作 4 维归一化 `[推力, ω]`、观测 36 维、奖励按式 (10)；含 `horizontal` / `vertical` 两条赛道，可选常值风扰。门尺寸、间距、起点位置、500 步上限为自定常量。 |
| `acmpc_repro/policy_helpers.py` | 构造 / 保存 / 加载 `MlpMpcPolicy`（AC-MPC）与 `MlpOnlyPolicy`（AC-MLP），以及观测归一化函数。设置 `ACMPC_T`（默认 2），按论文 Table II 取初始 log-std（-1.2 / -0.5）；保存为 `.pt`（权重 + kind + 观测均值方差）。 |
| `acmpc_repro/check_gate.py` | 环境与动力学自检，不训练、不建 MPC 策略；7 组断言，全过打印 `ALL CHECKS PASSED`。 |
| `acmpc_repro/train_gate.py` | 精简 PPO 训练循环（不调用 `PPO.learn`，原因见下），顶部常量切换 `POLICY = "mpc" / "mlp"`、`TRACK`、`TOTAL_STEPS`、`SAVE_EVERY_UPDATES`、`RESUME_EVERY_UPDATES`。每 `SAVE_EVERY_UPDATES`（默认 500）次更新覆盖最新模型 `results/models/<policy>_<track>.pt` 并另存快照 `results/models/ckpt/<policy>_<track>_upd00500.pt`（2.5M 步/1 万次更新约 20 个）；每 `RESUME_EVERY_UPDATES`（默认 20）次更新覆盖写断点 `results/models/<policy>_<track>_resume.pt`；日志 `results/train_<policy>_<track>.csv`。启动首行打印实际设备 `device=cuda / cpu`。 |
| `acmpc_repro/eval_gate.py` | 加载 `.pt`，在评估起点 3 m 立方内跑若干回合，报告成功率与成功回合平均速度（路程 / 用时）；顶部常量指定模型路径、赛道、回合数、风扰。 |
| `acmpc_repro/plot_train.py` | 读 `results/train_*.csv`，画 8 个子图（回报、回合长度、成功率、学习率、策略损失、价值损失、熵、单次更新耗时），浅色为原始值、实线为滑动平均，保存为同目录 `.png`；顶部常量指定日志路径、输出路径、平滑窗口。 |

**运行顺序**（均在仓库根目录、已 `conda activate acmpc`）：

```bash
python acmpc_repro/check_gate.py    # 1. 先确认环境/动力学/奖励都对
python acmpc_repro/train_gate.py    # 2. 训练；改顶部 POLICY / TRACK / TOTAL_STEPS
python acmpc_repro/eval_gate.py     # 3. 评估；改顶部 MODEL_PATH / TRACK / EPISODES / WIND_Y
python acmpc_repro/plot_train.py    # 4. 画训练曲线；改顶部 LOG_PATH / OUT_PATH / SMOOTH
```

**整体数据流**：

1. **环境一步**（`GateRacingEnv.step`）：策略给出 4 维动作 `a` → `action_to_control` 还原成物理控制量 `[总推力 N, ω_x, ω_y, ω_z]`（推力 `a[0]*(4*8.5/m)/2 + (4*8.5/m)/2`，限幅 `[0, 34] N`；角速度 `a[1:4]*[10,10,4]`）→ `DroneDx.forward` 积分 0.02 s → 有风则把 `F/m*dt` 加到速度上 → 判出界、判过门（两步在门平面异侧时线性插值求穿点，看落在门洞还是门框带）→ 按式 (10) 给奖励与 `crashed / success / truncated` → 返回 36 维观测。
2. **观测拼接**（`GateRacingEnv._obs`）：`[v(3), R 按行展开(9)] + 当前目标门四角点相对机体位置(12) + 下一扇门同上的 12 维`；最后一门时后面没有门，第二块补 0。观测归一化不在环境里做。
3. **策略前向**：`MlpMpcPolicy(obs, states)` 中，MLP 输出代价参数 → `IL_Env.mpc` 解可微 MPC → 取首步控制归一化成动作，再过 fork 的 `distr_identity` 高斯分布采样；`MlpOnlyPolicy` 直接 MLP 输出动作。两者都需要第二参数 `states`（10 维真实状态）。
4. **训练一次更新**（`train_gate.py`）：
   - `collect_rollout`：单环境采 250 步。每步先用在线统计的均值方差归一化观测、更新统计（`RunningMeanStd`），送入 `policy(obs, states)` 得到动作、价值、`log_prob`；动作交给 `env.step`；记录 `obs_n / states / action / reward / done / value / logp`。回合同样跨更新累计，结束时记入 `finished`（回报、步数、是否成功）。
   - `compute_gae`：按 γ=0.98、λ=0.95 反向算优势和回报；rollout 末步未结束时用 `predict_values` 估末价值。
   - `ppo_update`：学习率从 3e-4 线性降到 1e-5；10 个 epoch、每 epoch 一个 250 的 mini-batch；用 `policy.evaluate_actions(obs, actions, states)` 重算 `values / log_prob / entropy`（AC-MPC 会再解一次 MPC 并保留梯度，梯度经 `mpc.pytorch` 回传到策略网络）→ PPO-clip 策略损失（clip 0.2，优势批内标准化）+ 0.5 价值损失 − 0.001 熵 → 梯度裁剪 0.5 → `optimizer.step()`。
   - 每更新打印并写 CSV 一行：更新序号、累计步数、学习率、最近 20 个结束回合的平均回报 / 步数 / 成功率、三种损失、耗时；结束后存 `.pt`。
5. **评估**（`eval_gate.py`）：`load_policy` 读 `.pt`（同时取回训练期观测均值方差），每回合 `env.reset()`（3 m 立方起点）后逐步 `policy.predict(obs_n, env.state(), deterministic=True)`，累计路程和步数，完赛则记成功；输出成功率与成功回合平均速度。

**断点续训**：`train_gate.py` 每 `RESUME_EVERY_UPDATES = 20` 次更新覆盖写一次断点文件 `results/models/<policy>_<track>_resume.pt`，内容是策略权重、优化器状态（Adam 动量）、观测归一化统计（均值/方差/计数）、累计步数、更新序号、torch CPU/CUDA 随机数状态。中断后重新运行同一脚本，检测到该文件就自动读回并从断点那次更新之后继续：日志追加前先裁掉断点之后多写的行，中断时正在进行的那一回合不保留、从新回合开始（起点按 `SEED + update` 播种）。想从头训练就删掉断点文件（或把 `RESUME_EVERY_UPDATES` 设 0，启动时也会清空旧日志）；正常跑完断点文件保留，调大 `TOTAL_STEPS` 重跑即可接着延长训练。

**设备**：`train_gate.py` 首行 `device=` 是实际使用的设备，由 `torch.cuda.is_available()` 自动决定，不需要改代码；显存/算力不够时同一脚本也能直接在 CPU 上跑。

**为什么不直接用 `PPO.learn`**：fork 的 stable-baselines3（1.7.0a1）只改了 `BasePolicy.predict`、`ActorCriticPolicy.forward / evaluate_actions` 让它多收 `states`，但 `collect_rollouts`、`ppo.train` 都没把 `states` 传下去，直接调用会报 `TypeError`；所以 `train_gate.py` 自写约 100 行 PPO 循环，仍调用 fork 的两个策略类与 `mpc.pytorch`。

**与论文的差异**（受性能限制，只用于验证管线与趋势）：论文 100 环境 × 250 步、总约 1 万次迭代、mini-batch 25 000；这里 1 环境、每次更新 250 步、mini-batch 250、默认总步数 5 000；不实现 MPVE 扩展；观测归一化用在线累计均值方差近似论文的逐迭代统计；训练环境、赛道几何为自写。
