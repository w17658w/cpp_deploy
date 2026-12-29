# robot12/training — 12 腿机器人 SAC 训练

Genesis 物理引擎 + 手写 SAC（`sac_agent.py`）训练 12 腿棱柱腿机器人走平地并翻越障碍。

## 文件说明

| 文件 | 作用 |
|---|---|
| `SAC_vec_train.py` | 训练入口（`train`/`resume`/`play` 三种模式，向量化并行） |
| `env_genesis_vec.py` | Genesis 环境（平地/障碍地形、奖励、38 维状态含目标方向） |
| `sac_agent.py` | 手写 SAC（Actor/Critic/Alpha 自动调温） |
| `replay_memory.py` | 经验回放缓冲 |
| `requirements.txt` | pip 依赖清单 |
| `../contract/policy_contract.json` | 训练↔部署共享的状态/动作/权重格式契约 |

## 环境搭建（可复现）

从仓库根目录进入 `training/`，在同一个虚拟环境中安装 PyTorch、Genesis 和训练依赖。

### 1. 前置
- Python 3.10
- NVIDIA GPU + CUDA（torch 需 cu130 版）

### 2. 创建虚拟环境
```bash
cd training
python -m venv .venv
source .venv/bin/activate
```

Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1` 激活环境。

### 3. 安装 CUDA 版 PyTorch
```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
```

### 4. 安装 Genesis 和训练依赖

将下面的示例路径替换为本地 Genesis 1.4.5 源码目录，当前目录保持在 `training/`。

```bash
python -m pip install -e "/path/to/genesis-world-1.4.5"
python -m pip install -r requirements.txt
```

### 5. ⚠️ 关键坑：numpy 必须 pip/OpenBLAS 版，不能是 conda 的 MKL 版

如果 torch 是从 conda 环境带出来的（conda 的 numpy 是 MKL 版），会导致 Genesis 初始化渲染器时在
`trimesh.util.unitize` 崩 `0xc06d007f`（ERROR_MOD_NOT_FOUND）。

解决：在 venv 里用 pip 覆盖装 numpy/scipy（不碰 conda 环境）：
```bash
python -m pip install --ignore-installed numpy==2.2.6 scipy==1.15.3
```

### 6. 运行
```bash
# 平地学走路（TERRAIN 在 SAC_vec_train.py 顶部，默认 "flat"）
python SAC_vec_train.py train 6000 8

# 续训 / 回放
python SAC_vec_train.py resume 6000 8
python SAC_vec_train.py play 5 1
```

## 38 维状态与目标方向

`env_genesis_vec.py` 的状态是 38 维（36 维旧版见 git 历史）：

| 段 | 含义 |
|---|---|
| `[0:12]` | 上一命令腿长归一化 `2*(cmd-0.05)/0.1` |
| `[12:15]` | roll / pitch / yaw（机体系 rad） |
| `[15:18]` | 角速度（机体系 rad/s） |
| `[18:30]` | 12 腿触地 0/1 |
| `[30:33]` | 比力（机体系，g） |
| `[33:36]` | 本步三欧拉角增量（wrapped） |
| `[36:38]` | **目标方向** `[cos(θ_cmd−yaw), sin(θ_cmd−yaw)]` |

训练或续训的第一次重置使用 `weighted` 采样，随后每次训练重置使用 `grid` 采样，扇区每轮漂移 3°。
回放与 `run_eval` 在 `[0, 2π)` 上均匀采样。每 20 轮另测 12 个间隔 30° 的固定方向，
每个方向统计到首次终止或 200 步，更新的方向权重随检查点保存，供续训首次重置使用。
五项奖励 alive / progress / velocity / milestone / lateral 均以该方向为参考。
最后两维表示相对机身的方向，不包含速度幅度。

部署端对应实现：`deploy/src/control/state.cpp` 组装 `[36:38]`，
`deploy/src/io/rc_input.*` 把遥控杆转成方向，契约见 `contract/policy_contract.json`。
训练产物 `models/actor_goal38.bin`（38 维布局，81968 floats）已入库。

`robot_params.yaml` 的 `robot.urdf_file` 默认指向 `../assets/robot12/urdf/sphere_robot_aligned.urdf`。
相对路径优先从配置文件目录查找，找不到时再尝试当前工作目录。外部模型也可以填写绝对路径。
网格路径相对 URDF 文件解析，请保留 `assets/robot12/meshes/` 的目录结构和文件名大小写。

## 训练产物

默认写到运行目录下的 `record data - net/`（权重/checkpoint）和 `record data - reward/`（诊断 XLS/PNG），
已加入 `.gitignore`（仓库根），不会进 git。
