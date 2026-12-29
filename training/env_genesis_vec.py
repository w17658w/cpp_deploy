import math
from pathlib import Path

import numpy as np
from gym import spaces

import yaml

import genesis as gs

_gs_inited = False


def _load_robot_params():
    """加载 sim-to-real 机器人物理参数（robot_params.yaml，与部署端 config.yaml 共用同一物理量）。"""
    path = Path(__file__).resolve().with_name('robot_params.yaml')
    with path.open(encoding='utf-8') as f:
        params = yaml.safe_load(f)

    urdf = Path(params['robot']['urdf_file']).expanduser()
    # 优先按配置文件目录解析，兼容旧配置中相对工作目录的路径。
    for candidate in (path.parent / urdf, urdf):
        if candidate.is_file():
            params['robot']['urdf_file'] = str(candidate.resolve())
            return params
    raise FileNotFoundError(f"{path} 中的 robot.urdf_file 不存在，检查路径 {urdf}")


ROBOT_PARAMS = _load_robot_params()


def _ensure_gs_init(backend):
    global _gs_inited
    if not _gs_inited:
        gs.init(backend=backend)
        _gs_inited = True


def _build_wave_heightfield(size_m=12.0, h_scale=0.25, v_scale=0.005, num_waves=12.0, amplitude=0.05):   #生成高度场
    n = int(size_m / h_scale) + 1
    A = 0.5 * amplitude / v_scale
    div = (n - 1) / (num_waves * 2 * np.pi)
    yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return (A * np.cos(yy / div) + A * np.sin(xx / div)).astype(np.float32)


def _quat_to_euler_batch(q):
    """批量四元数 (N,4) (w,x,y,z) -> 欧拉角 (N,3)，与 PyBullet getEulerFromQuaternion 同约定。"""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.stack([roll, pitch, yaw], axis=-1)


def _quat_to_rotmat_batch(q):
    """批量四元数 (N,4) (w,x,y,z) -> 旋转矩阵 (N,3,3)，body->world（R^T 即 world->body）。"""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r = np.stack([
        np.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], axis=-1),
        np.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], axis=-1),
        np.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], axis=-1),
    ], axis=-2)
    return r


def _quat_multiply_batch(q1, q2):
    """批量四元数乘法（Hamilton 积）q1 ⊗ q2，(N,4) (w,x,y,z)。"""
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return np.stack([w, x, y, z], axis=-1)


# 自然机身系 = 三脚落地姿态（leg3+leg1+leg2 着地）；SPAWN_QUAT_INV = 出生四元数的共轭（状态姿态乘它后，三脚落地时=0）
NATURAL_FRAME_QUAT = np.array(ROBOT_PARAMS['natural_frame']['spawn_quat'], dtype=np.float32)   # (w,x,y,z)
SPAWN_QUAT_INV = NATURAL_FRAME_QUAT * np.array([1.0, -1.0, -1.0, -1.0], dtype=np.float32)     # 共轭


# ---- 障碍任务参数（本 goal 版：任意方向走，无固定终点，障碍默认不用）----
OBSTACLE_YS = [1.0, 2.0]         # 两个 10cm 障碍中心 y（goal 版默认 flat 不用）
OBSTACLE_SIZE = (2.0, 0.1, 0.1)  # (x 2m, y 0.1m, z 0.1m)
OBSTACLE_TOP_Z = 0.1             # 障碍顶高
SPAWN_Z_FLAT = float(ROBOT_PARAMS['robot']['spawn_z'])   # 平地初始 z（从 robot_params.yaml 读）
SPAWN_Z_WAVE = 0.219             # 波浪地形初始 z

# 目标方向：每局随机采样，单位向量（[vx_cmd, vy_cmd]）；里程碑步长沿用原版 0.15m
MILESTONE_STEP = 0.15

# 走歪惩罚（横向走廊）：lat = 位置在垂直于命令方向上的分量，|lat| 超死区后线性罚。
# 依据：best_ep2025 实测 150°/210° 走 4m 时横漂 1.5-1.8m，180°/0°/60° 只漂 0.11-0.24m。
# D=0.30 在 4m 处折算 4.3°、1m 处 16.7°；只咬歪的两个扇区，不碰走直的。
LAT_K = 0.30          # 权重（负向，每步结算）
LAT_DEADBAND = 0.30   # 死区（m）；收窄路线 0.30 → 0.20 → 0.10


class VecRobotEnvGoal:
    """目标方向条件化版：状态 38 维（36 维 + 2 维目标方向），机器人朝命令方向走（任意方向）。

    与 VecRobotEnv 的区别：
      - 状态加 [36:38] = 【相对机体】目标方向 [cos(θ−yaw), sin(θ−yaw)]（每局随机采样 θ）。
      - 奖励把「朝 +y」全部改成「投影到命令方向」：alive/progress/velocity/milestone，
        另加一项 lateral（垂直于命令方向的横向偏差，死区外线性罚），压"走歪"。
      - 去掉 fin（无固定终点）、去掉 vec 的 distance（它写死 x=0，不适用于任意方向）。
    """
    def __init__(self, n_envs=8, render=False, terrain="flat"):
        self.n_envs = n_envs
        self.render = render
        self.terrain = terrain    # "flat"=平地 | "obstacle"=平地+两个10cm墙 | "wave"=波浪

        # 空间定义
        self.action_space = spaces.Box(low=np.array([0.01] * 12), high=np.array([0.09] * 12), dtype=np.float32)
        # 38 维状态：36 维（真机可观测） + 2 维目标方向
        self.state_space = spaces.Box(np.array([-5.0] * 38), np.array([5.0] * 38), dtype=np.float32)

        _ensure_gs_init(gs.gpu)

        self.scene = gs.Scene(
            show_viewer=render,
            sim_options=gs.options.SimOptions(dt=1 / 240, gravity=(0, 0, -9.8)),
            rigid_options=gs.options.RigidOptions(enable_torsional_friction=True),
        )
        if self.terrain == "wave":
            self.floor = self.scene.add_entity(gs.morphs.Terrain(
                pos=(-6.0, -6.0, 0.0),
                horizontal_scale=0.25,
                vertical_scale=0.005,
                height_field=_build_wave_heightfield(num_waves=12.0, amplitude=0.05),
                name="wave_12_005_flat6",
            ))
            self.spawn_z = SPAWN_Z_WAVE
        else:
            self.floor = self.scene.add_entity(gs.morphs.Plane())
            self.obstacles = []
            if self.terrain == "obstacle":
                for yc in OBSTACLE_YS:
                    self.obstacles.append(self.scene.add_entity(gs.morphs.Box(
                        pos=(0.0, yc, OBSTACLE_TOP_Z / 2.0),
                        size=OBSTACLE_SIZE,
                        fixed=True,
                    )))
            self.spawn_z = SPAWN_Z_FLAT

        self.robot = self.scene.add_entity(gs.morphs.URDF(
            file=ROBOT_PARAMS['robot']['urdf_file'],
            pos=(0.0, 0.0, self.spawn_z),
            quat=tuple(float(v) for v in NATURAL_FRAME_QUAT),
        ))
        self.scene.build(n_envs=n_envs, env_spacing=(13.0, 13.0))

        # 关节
        self._joint_dofs = list(range(6, self.robot.n_dofs))
        assert len(self._joint_dofs) == 24, f"期望 24 关节 dof，实际 {len(self._joint_dofs)}"

        # 动力学参数
        _kp = ROBOT_PARAMS['joint']['kp']
        _kv = ROBOT_PARAMS['joint']['kv']
        _f = ROBOT_PARAMS['joint']['force_limit_N']
        self.robot.set_dofs_kp(_kp, dofs_idx_local=self._joint_dofs)
        self.robot.set_dofs_kv(_kv, dofs_idx_local=self._joint_dofs)
        self.robot.set_dofs_force_range(-_f, _f, dofs_idx_local=self._joint_dofs)

        # 物理参数
        _base_link = next(l for l in self.robot.links if l.name == "base_link")
        self._base_link_idx = _base_link.idx_local
        _base_link.set_mass(ROBOT_PARAMS['robot']['base_mass_kg'])
        self.robot.set_friction(ROBOT_PARAMS['robot']['friction'])
        self.robot.set_friction_torsional(0.005)
        self.robot.set_friction_rolling(0.0)
        try:
            self.floor.set_friction(1.0)
        except Exception as e:
            print("[warn] floor.set_friction 失败（跳过）:", repr(e))

        # 每环境状态缓冲
        self.flag = np.zeros(n_envs, dtype=np.int32)
        self.step_count = np.zeros(n_envs, dtype=np.int32)
        self.window_start_pos = np.zeros((n_envs, 3), dtype=np.float32)
        self.last_cmd = np.full((n_envs, 12), 0.03, dtype=np.float32)
        self.last_target = np.zeros((n_envs, 12), dtype=np.float32)
        self.max_leg_velocity = ROBOT_PARAMS['joint']['velocity_limit_m_s']
        self.cmd_dir = np.zeros((n_envs, 2), dtype=np.float32)      # 目标方向（单位向量）
        # 方向采样模式：
        #   "grid"     = 每个环境长期负责一个扇区（360°/n_envs 均布 + ±jitter 抖动），扇区相位每轮慢漂
        #   "uniform"  = 每局 uniform(0, 2π) 全随机（原口径，评估必须用这个，否则 eval 数字不可比）
        #   "weighted" = 12 个 30° bin，按 bin_weights 加权采样；差 bin 权重高，逼策略探索
        self.sample_mode = "uniform"
        self.sector_phase_deg = 0.0      # 扇区网格整体相位（度），训练时每轮 +3° 慢漂
        self.sector_jitter_deg = 8.0     # 每局在自身扇区内随机抖动的半宽（度）
        self.bin_weights = np.ones(12, dtype=np.float32)   # 12 bin × 30° 的采样权重
        self.max_progress = np.zeros(n_envs, dtype=np.float32)      # 沿命令方向的最大进度
        self.milestone_count = np.zeros(n_envs, dtype=np.int32)
        self.action_old = np.zeros((n_envs, 24), dtype=np.float32)
        self.action_24 = np.zeros((n_envs, 24), dtype=np.float32)
        self._motion_change = None
        self.index = []
        self.index_old = []
        self.hand_control = 1

        self.reset()

    # ------------------------------------------------------------------
    def _reset_envs(self, envs_idx, cmd_angles_rad=None):
        """重置指定环境，默认采样新目标方向，探测时可为各环境指定方向角。"""
        idx = np.asarray(envs_idx)
        if idx.ndim == 0:
            idx = idx[None]
        if cmd_angles_rad is not None and np.shape(cmd_angles_rad) != (idx.size,):
            raise ValueError(f"需要 {idx.size} 个目标方向角，实际形状为 {np.shape(cmd_angles_rad)}")
        if idx.size == self.n_envs:
            self.scene.reset()
        else:
            self.scene.reset(envs_idx=idx.tolist())

        pos = np.tile(np.array([0.0, 0.0, self.spawn_z], dtype=np.float32), (idx.size, 1))
        quat = np.tile(NATURAL_FRAME_QUAT, (idx.size, 1))
        self.robot.set_pos(pos, envs_idx=idx.tolist(), zero_velocity=True)
        self.robot.set_quat(quat, envs_idx=idx.tolist(), zero_velocity=True)
        self.robot.set_dofs_position(np.zeros((idx.size, 24), dtype=np.float32),
                                     dofs_idx_local=self._joint_dofs,
                                     envs_idx=idx.tolist(), zero_velocity=True)

        self.flag[idx] = 0
        self.step_count[idx] = 0
        self.last_cmd[idx] = 0.03
        self.last_target[idx] = 0.0
        self.milestone_count[idx] = 0
        self.max_progress[idx] = 0.0
        self.action_old[idx] = 0.0
        self.action_24[idx] = 0.0

        # 采样目标方向（每局固定一个方向，单位向量）
        # grid 模式：env i 固定负责第 i 个扇区（间隔 360°/n_envs），只在本扇区内抖动 ±jitter，
        #            全局相位 sector_phase_deg 每轮慢漂，使所有扇区长期都被覆盖到。
        # uniform 模式：原行为，每局 uniform(0, 2π) 全随机。
        if cmd_angles_rad is not None:
            theta = cmd_angles_rad
        elif self.sample_mode == "grid":
            spacing = 2.0 * np.pi / self.n_envs
            jit = np.deg2rad(np.random.uniform(-self.sector_jitter_deg,
                                               self.sector_jitter_deg, size=idx.size))
            theta = np.deg2rad(self.sector_phase_deg) + spacing * idx + jit
        elif self.sample_mode == "weighted":
            # 12 个 30° bin 按权重采样；bin 中心 = bin_idx * 30°，bin 内 ±jitter 抖动
            bins = np.random.choice(12, size=idx.size, p=self.bin_weights / self.bin_weights.sum())
            jit = np.deg2rad(np.random.uniform(-self.sector_jitter_deg,
                                               self.sector_jitter_deg, size=idx.size))
            theta = np.deg2rad(bins * 30.0) + jit
        else:
            theta = np.random.uniform(0.0, 2.0 * np.pi, size=idx.size)
        self.cmd_dir[idx] = np.stack([np.cos(theta), np.sin(theta)], axis=-1)

        if self._motion_change is not None:
            self._motion_change[idx] = 0.0

    def reset(self, envs_idx=None, *, cmd_angles_rad=None):
        """全部或部分重置。返回 (N,38) 状态。"""
        if envs_idx is None:
            envs_idx = np.arange(self.n_envs)
        self._reset_envs(envs_idx, cmd_angles_rad)
        return self._get_state(), self.hand_control

    def reset_dones(self, dones):
        """将 done=True 的环境单独重置（异步重置），返回更新后的 (N,38) 状态。"""
        done_idx = np.nonzero(dones)[0]
        if done_idx.size > 0:
            self._reset_envs(done_idx)
        return self._get_state()

    def advance_phase(self, deg=3.0):
        """把扇区网格整体相位慢漂 deg 度（每训练轮调用一次，使 12 个扇区在长期内被平滑覆盖）。"""
        self.sector_phase_deg = (self.sector_phase_deg + deg) % 360.0

    # ------------------------------------------------------------------
    def step(self, actions):
        """批量推进：actions (N,12) -> (N,38) 状态 / (N,) reward / (N,) done / info。"""
        actions = np.clip(np.asarray(actions, dtype=np.float32), 0.01, 0.09)
        self.last_cmd = actions.copy()
        max_delta = self.max_leg_velocity * (30.0 / 240.0)
        actions = np.clip(actions, self.last_target - max_delta, self.last_target + max_delta)
        self.last_target = actions.copy()

        body_old = self._get_pos()
        ori_old = _quat_to_euler_batch(self._get_quat())

        targets = np.repeat(actions, 2, axis=1)
        self.robot.control_dofs_position(targets, dofs_idx_local=self._joint_dofs)

        for _ in range(30):
            self.scene.step()

        self.action_old = self._get_dof_pos()
        self.action_24 = self.action_old.copy()
        body_new = self._get_pos()
        ori_new = _quat_to_euler_batch(self._get_quat())
        delta = ori_new - ori_old
        delta = (delta + np.pi) % (2 * np.pi) - np.pi
        self._motion_change = delta

        # 命令方向（单位向量）
        cx = self.cmd_dir[:, 0]
        cy = self.cmd_dir[:, 1]
        dx = body_new[:, 0] - body_old[:, 0]
        dy = body_new[:, 1] - body_old[:, 1]
        dz = body_new[:, 2] - body_old[:, 2]

        # 卡死 flag：沿命令方向无位移 且 z 不上升
        proj_disp = dx * cx + dy * cy
        self.flag += ((np.abs(proj_disp) < 1e-6) & (dz < 1e-4)).astype(np.int32)
        self.step_count += 1

        # ---------------- 奖励（朝命令方向） ----------------
        # alive：每 8 步一个窗口，净位移投影到命令方向
        window = 8
        sc = self.step_count
        new_window = (sc % window == 1)
        self.window_start_pos = np.where(new_window[:, None], body_old, self.window_start_pos)
        alive = np.zeros(self.n_envs, dtype=np.float32)
        end_window = sc % window == 0
        if np.any(end_window):
            disp = np.stack([body_new[:, 0] - self.window_start_pos[:, 0],
                             body_new[:, 1] - self.window_start_pos[:, 1]], axis=-1)
            proj = disp[:, 0] * cx + disp[:, 1] * cy
            alive = np.where(proj > 0.01, 0.5, -0.2)
            alive = np.where(end_window, alive, 0.0)
        alive_r = alive

        # progress：位移投影到命令方向
        progress_r = proj_disp * 100.0

        # velocity：速度投影到命令方向
        v = self._get_vel()
        v_cmd = v[:, 0] * cx + v[:, 1] * cy
        velocity_penalty = v_cmd * 10.0

        # milestone：沿命令方向累计进度（单调递增，防退回去重复给）
        proj_pos = body_new[:, 0] * cx + body_new[:, 1] * cy
        self.max_progress = np.maximum(self.max_progress, proj_pos)
        new_mc = (self.max_progress // MILESTONE_STEP).astype(np.int32)
        milestone_r = (new_mc - self.milestone_count).astype(np.float32) * 10.0
        self.milestone_count = np.maximum(self.milestone_count, new_mc)

        # lateral（走歪惩罚）：位置在垂直命令方向上的分量 lat，
        # 死区 LAT_DEADBAND 内不罚，超出部分线性罚。用绝对位置=走廊语义（越走远容忍越小）
        lat_pos = -body_new[:, 0] * cy + body_new[:, 1] * cx
        lat_r = -LAT_K * np.maximum(0.0, np.abs(lat_pos) - LAT_DEADBAND)

        # 奖励：5 项 = alive + progress + velocity + milestone + lateral（无 fin）
        rewards = alive_r + progress_r + velocity_penalty + milestone_r + lat_r

        # 奖励分解（训练诊断用）
        reward_comp = np.stack([alive_r, progress_r, velocity_penalty, milestone_r, lat_r],
                               axis=-1)  # (N,5)

        states = self._get_state()
        dones = self._get_done()
        info = {"reward_comp": reward_comp, "max_y": self.max_progress.copy(),
                "net_y": self.max_progress.copy(), "flag": self.flag.copy(),
                "penalty_extras": np.zeros((self.n_envs, 5), dtype=np.float32)}  # 占位，兼容原训练脚本诊断

        return states, rewards, dones, info

    # ------------------------------------------------------------------
    def _get_pos(self):
        return np.asarray(self.robot.get_pos().cpu().numpy(), dtype=np.float32)

    def _get_quat(self):
        return np.asarray(self.robot.get_quat().cpu().numpy(), dtype=np.float32)

    def _get_vel(self):
        return np.asarray(self.robot.get_vel().cpu().numpy(), dtype=np.float32)

    def _get_ang(self):
        return np.asarray(self.robot.get_ang().cpu().numpy(), dtype=np.float32)

    def _get_specific_force(self, R_body2world):
        a = self.robot.get_links_acc(links_idx_local=[self._base_link_idx], relative=False)
        a = np.asarray(a.cpu().numpy(), dtype=np.float32).reshape(self.n_envs, 3)
        g = np.array([0.0, 0.0, -9.8], dtype=np.float32)
        sf_world = a - g
        sf_body = np.einsum('nij,nj->ni', np.transpose(R_body2world, (0, 2, 1)), sf_world)
        return sf_body

    def _get_dof_pos(self):
        return np.asarray(self.robot.get_dofs_position().cpu().numpy(),
                          dtype=np.float32)[:, 6:]

    def _get_contact_links(self):
        contacts = self.robot.get_contacts(with_entity=None, exclude_self_contact=True)
        valid = contacts["valid_mask"].cpu().numpy()
        link_a = contacts["link_a"].cpu().numpy()
        link_b = contacts["link_b"].cpu().numpy()
        local = []
        for i in range(self.n_envs):
            links = set()
            va = link_a[i][valid[i]]
            vb = link_b[i][valid[i]]
            for v in va:
                if self.robot.link_start <= v < self.robot.link_end:
                    links.add(int(v) - self.robot.link_start)
            for v in vb:
                if self.robot.link_start <= v < self.robot.link_end:
                    links.add(int(v) - self.robot.link_start)
            local.append(links)
        return local

    def _get_done(self):
        return (self.flag > 100).copy()

    # ------------------------------------------------------------------
    def _get_state(self):
        """批量 38 维状态：36 维（真机可观测） + 2 维【相对机体】目标方向。

        [36:38] = [cos(θ−yaw), sin(θ−yaw)]：θ 是世界系命令方向，yaw 是当前机身朝向。
        语义 = "命令方向在我机头前方偏多少度" —— 让策略先转向把这一对压到 (1,0)，再往前走。
        注意：self.cmd_dir 仍是世界系单位向量（奖励用它算投影），复杂旋转只在观测里做。
        """
        last_cmd_norm = 2.0 * (self.last_cmd - 0.05) / 0.1     # (N,12)

        quat = _quat_multiply_batch(
            np.tile(SPAWN_QUAT_INV, (self.n_envs, 1)), self._get_quat())  # (N,4) 自然机身系四元数
        body_ori = _quat_to_euler_batch(quat)                  # (N,3)
        R = _quat_to_rotmat_batch(quat)                        # (N,3,3) 自然机身系 -> world
        R_t = np.transpose(R, (0, 2, 1))                       # world -> 自然机身系

        w = np.einsum('nij,nj->ni', R_t, self._get_ang())      # (N,3) 机体系角速度

        contact_link = np.zeros((self.n_envs, 12), dtype=np.float32)
        for i, links in enumerate(self._get_contact_links()):
            for link_idx in links:
                if link_idx >= 2 and link_idx % 2 == 0:
                    leg = link_idx // 2 - 1
                    if 0 <= leg < 12:
                        contact_link[i, leg] = 1.0
        self.index_old = self.index
        self.index = [np.nonzero(c)[0].tolist() for c in contact_link]

        sf_body = self._get_specific_force(R) / 9.8            # (N,3)

        motion_change = (self._motion_change if self._motion_change is not None
                         else np.zeros((self.n_envs, 3), dtype=np.float32))

        # 目标方向转成相对机体系：把世界系单位向量绕 -yaw 转一下就得到 (cos(θ−yaw), sin(θ−yaw))
        yaw = body_ori[:, 2]
        cw, sw = self.cmd_dir[:, 0], self.cmd_dir[:, 1]
        cmd_rel = np.stack([cw * np.cos(yaw) + sw * np.sin(yaw),
                            sw * np.cos(yaw) - cw * np.sin(yaw)], axis=-1)   # (N,2)

        return np.concatenate([last_cmd_norm, body_ori, w, contact_link,
                               sf_body, motion_change, cmd_rel], axis=-1)   # (N, 38)


if __name__ == "__main__":
    env = VecRobotEnvGoal(n_envs=8)
    obs, hand = env.reset()
    print("reset 状态形状:", obs.shape, "| hand_control:", hand)
    for t in range(50):
        actions = np.random.uniform(0.01, 0.09, (env.n_envs, 12)).astype(np.float32)
        states, rewards, dones, info = env.step(actions)
        if t % 10 == 0:
            print(f"t={t} reward均值={rewards.mean():.2f} done数={int(dones.sum())}")
        env.reset_dones(dones)
    print("并行环境验证完成")
