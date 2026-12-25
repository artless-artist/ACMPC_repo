"""按论文 §IV 自写的穿门竞速环境（论文没公开训练环境与赛道几何，这里补一个等价任务）。

约定（与仓库自带策略、动力学保持一致）：
- 状态 10 维 [p(3), q(4, wxyz), v(3)]，直接喂给 drone.DroneDx；
- 动作 4 维归一化向量：a[0] 是归一化总推力，a[1:4] 是归一化体角速度；
  归一化常数与 mlp_mpc_policy.py 里的 force_mean / force_std / omega_max 完全相同，
  这样环境可以原样接策略输出，不用在中间再换算一次；
- 观测 36 维：[v(3), R 展开(9)] + 当前目标门和下一扇门的 4 个角点相对位置(2×12)；
- 奖励按论文式 (10)：碰撞 -10，过门 +10，完赛 +10，其余每步
  「到当前目标门心的距离减少量 - 0.01 * |体角速度|」；
- 观测归一化不在这里做，训练时统计再除（见 train_gate.py）。

门的尺寸、间距、起点高度、回合上限论文均未给出，取下面常量，实验时按需要改。
"""
import os
import sys

import numpy as np
import torch
from gym import Env, spaces
from gym.utils import seeding

# acmpc_repro/ 在仓库根下，把仓库根加进 sys.path 才能 import 仓库自带的包
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diff_mpc_drones import drone

# ---- 回合与奖励常数（论文 §IV-A 式 10）----
MAX_STEPS = 500              # 一回合最多 500 步 × 0.02 s = 10 s
B_RATE_PENALTY = 0.01        # 式 (10) 里体角速度惩罚系数 b
REWARD_COLLISION = -10.0
REWARD_GATE = 10.0
REWARD_FINISH = 10.0

# ---- 赛道几何（论文未公布数值，自定）----
GATE_HALF_SIZE = 0.75        # 门洞半边长，即 1.5 m 见方
GATE_FRAME_WIDTH = 0.25      # 门框宽度：穿越点落在门洞外、半边长 +0.25 m 内算撞门框
N_FUTURE_GATES = 2           # 论文 G = 2：观测当前目标门与下一扇门
INIT_CUBE_TRAIN = 1.0        # 训练时起点在名义点周围 1 m 立方内均匀采样
INIT_CUBE_EVAL = 3.0         # 评估时起点在 3 m 立方内均匀采样

# ---- 观测维度 ----
QUAD_OBS_DIM = 12                                  # [v(3), R 展开(9)]
CORNERS_PER_GATE = 4                               # 门的四个角点
TRACK_OBS_PER_GATE = CORNERS_PER_GATE * 3          # 每个角点给相对机体的 (x, y, z)
OBS_DIM = QUAD_OBS_DIM + N_FUTURE_GATES * TRACK_OBS_PER_GATE   # 12 + 24 = 36


def quat_to_rotmat(q):
    """四元数 (w, x, y, z) → 机体到世界的旋转矩阵，与 drone.rotate_quat 约定一致。"""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


class Gate:
    """方形门：中心、穿过方向法向 normal（也是飞行方向）、门面内两轴 e1 / e2。"""

    def __init__(self, center, normal, e1, e2):
        self.center = np.asarray(center, dtype=np.float64)
        self.normal = np.asarray(normal, dtype=np.float64) / np.linalg.norm(normal)
        self.e1 = np.asarray(e1, dtype=np.float64) / np.linalg.norm(e1)
        self.e2 = np.asarray(e2, dtype=np.float64) / np.linalg.norm(e2)
        self.half_size = GATE_HALF_SIZE

    def corners(self):
        """四个角点的世界坐标，形状 (4, 3)，观测里要减去机体位置。"""
        h, c = self.half_size, self.center
        return np.stack([
            c - h * self.e1 - h * self.e2,
            c - h * self.e1 + h * self.e2,
            c + h * self.e1 - h * self.e2,
            c + h * self.e1 + h * self.e2,
        ]).astype(np.float32)

    def in_plane(self, point):
        """点在门面内两轴上的坐标 (u, w)，|u|, |w| 都在半边长内算从门洞穿过。"""
        rel = point - self.center
        return float(rel @ self.e1), float(rel @ self.e2)


def make_track(start, gate_centers, normal, e1, e2, bounds_lo, bounds_hi):
    """把一组门和起点打包成赛道描述字典；新增赛道照这个格式写即可。"""
    return {
        "start": np.array(start, dtype=np.float64),
        "gates": [Gate(c, normal, e1, e2) for c in gate_centers],
        "bounds_lo": np.array(bounds_lo, dtype=np.float64),   # 越界或触地算坠毁
        "bounds_hi": np.array(bounds_hi, dtype=np.float64),
    }


TRACKS = {
    # 水平赛道：从 x=0 出发沿 +x 穿过 3 个竖直门，门心都在 y=0, z=5
    "horizontal": make_track(
        start=(0.0, 0.0, 5.0),
        gate_centers=[(5.0, 0.0, 5.0), (9.0, 0.0, 5.0), (13.0, 0.0, 5.0)],
        normal=(1.0, 0.0, 0.0), e1=(0.0, 1.0, 0.0), e2=(0.0, 0.0, 1.0),
        bounds_lo=(-3.0, -4.0, 0.5), bounds_hi=(16.0, 4.0, 9.5)),
    # 垂直赛道：从 z=9 出发沿 -z 向下穿过 3 个水平门
    "vertical": make_track(
        start=(0.0, 0.0, 9.0),
        gate_centers=[(0.0, 0.0, 6.5), (0.0, 0.0, 4.5), (0.0, 0.0, 2.5)],
        normal=(0.0, 0.0, -1.0), e1=(1.0, 0.0, 0.0), e2=(0.0, 1.0, 0.0),
        bounds_lo=(-4.0, -4.0, 0.5), bounds_hi=(4.0, 4.0, 12.0)),
}


class GateRacingEnv(Env):
    """gym 0.21 接口的穿门环境。额外提供 state()，因为 fork 的策略前向要真实状态。"""

    def __init__(self, track="horizontal", init_cube_size=INIT_CUBE_TRAIN,
                 wind_force=None):
        """track: TRACKS 里的名字；init_cube_size: 起点采样立方体边长；
        wind_force: 常值世界系外力 (N)，None 表示无风。"""
        spec = TRACKS[track]
        self.start = spec["start"]
        self.gates = spec["gates"]
        self.bounds_lo = spec["bounds_lo"]
        self.bounds_hi = spec["bounds_hi"]
        self.init_cube_size = float(init_cube_size)
        self.wind_force = None if wind_force is None else np.asarray(wind_force, dtype=np.float64)

        # 用仓库自己的动力学积分，保证训练/评估的模型和 MPC 里的模型完全一致
        self.dx = drone.DroneDx(device="cpu")
        self.mass = float(self.dx.mass)
        self.dt = float(self.dx.dt)
        self.thrust_max_total = 4.0 * float(self.dx.thrust_max)      # 四电机总推力上限 34 N
        self.omega_max = self.dx.omega_max.numpy().astype(np.float64)  # [10, 10, 4] rad/s
        # 推力归一化常数：与 mlp_mpc_policy.py 一致，force_mean = force_std = 最大推力加速度 / 2。
        # 于是 a[0]=-1 对应 0 N，a[0]=+1 对应满推力 34 N，a[0]≈0.2165 对应悬停推力。
        self.force_mean = (self.thrust_max_total / self.mass) / 2.0
        self.force_std = self.force_mean

        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)

        # 内部状态放在 _state，避免和 state() 方法重名
        self._state = None
        self.target_index = 0      # 当前要穿的是第几个门
        self.steps = 0             # 本回合已走步数
        self.np_random = None

    def seed(self, seed=None):
        """gym 0.21 的播种接口，reset 里的起点随机采样用它。"""
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def state(self):
        """返回 10 维真实状态 [p, q, v]，给 fork 策略的 predict 用（不是网络输入）。"""
        return self._state.astype(np.float32)

    def set_state(self, state):
        """直接写状态，自检脚本构造特定场景时用。"""
        self._state = np.asarray(state, dtype=np.float64).copy()

    def _obs(self):
        """拼 36 维观测：机体观测量 + 目标门、下一扇门的角点相对坐标。"""
        p, q, v = self._state[0:3], self._state[3:7], self._state[7:10]
        parts = [v, quat_to_rotmat(q).reshape(-1)]
        for offset in range(N_FUTURE_GATES):
            idx = self.target_index + offset
            if idx < len(self.gates):
                # 每个角点坐标减去机体位置，再按角点顺序拼成 12 维
                parts.append((self.gates[idx].corners() - p).reshape(-1))
            else:
                # 后面没有门时补 0（论文没说尾部门怎么填）
                parts.append(np.zeros(TRACK_OBS_PER_GATE, dtype=np.float32))
        return np.concatenate(parts).astype(np.float32)

    def reset(self):
        """回到回合初始：水平姿态、零速度，位置在起点周围立方体内均匀采样。"""
        if self.np_random is None:
            self.seed()
        half = self.init_cube_size / 2.0
        s = np.zeros(10, dtype=np.float64)
        s[0:3] = self.start + self.np_random.uniform(-half, half, 3)
        s[3] = 1.0                 # 四元数 w=1 即水平姿态
        self._state = s
        self.target_index = 0
        self.steps = 0
        return self._obs()

    def action_to_control(self, action):
        """归一化动作 → 物理控制量 [总推力 N, wx, wy, wz rad/s]。

        a[0] 先乘 force_std 加 force_mean 得到推力加速度，再乘质量得推力，限幅 [0, 34] N；
        a[1:4] 乘 omega_max 并限幅到 ±omega_max。
        """
        action = np.clip(action, -1.0, 1.0)
        thrust = action[0] * self.force_std + self.force_mean        # 推力加速度 m/s^2
        thrust = float(np.clip(thrust * self.mass, 0.0, self.thrust_max_total))
        omega = np.clip(action[1:4] * self.omega_max, -self.omega_max, self.omega_max)
        return np.array([thrust, omega[0], omega[1], omega[2]], dtype=np.float32)

    def step(self, action):
        """走一步：动作 → 物理控制量 → DroneDx 积分一步 → 算奖励与终止。"""
        prev_pos = self._state[0:3].copy()
        control = self.action_to_control(action)
        omega = control[1:4]

        # DroneDx.forward 是批量的，这里包成 (1, 10) 的 tensor 推进 0.02 s
        state_t = torch.tensor(self._state[None, :], dtype=torch.float32)
        control_t = torch.tensor(control[None, :], dtype=torch.float32)
        with torch.no_grad():
            next_state = self.dx.forward(state_t, control_t)[0].numpy().astype(np.float64)

        # 常值风扰：把外力按一步时间折成速度增量加到状态上（论文评估用的 11.5 N 阵风）
        if self.wind_force is not None:
            next_state[7:10] += self.wind_force / self.mass * self.dt

        pos = next_state[0:3]
        gate = self.gates[self.target_index]
        info = {"crashed": False, "success": False, "truncated": False}

        # 1) 出界或触地：碰撞结束
        if np.any(pos < self.bounds_lo) or np.any(pos > self.bounds_hi):
            info["crashed"] = True
            reward, done = REWARD_COLLISION, True
        else:
            # 2) 过门判定：两步在门平面两侧，沿飞行方向的投影由 <=0 变 >0
            d_prev = float((prev_pos - gate.center) @ gate.normal)
            d_cur = float((pos - gate.center) @ gate.normal)
            reward, done = None, False
            if d_prev <= 0.0 < d_cur:
                # 在两点连线与门平面的交点上判断落点位置
                cross = prev_pos + d_prev / (d_prev - d_cur) * (pos - prev_pos)
                u, w = gate.in_plane(cross)
                half = gate.half_size
                if max(abs(u), abs(w)) <= half:
                    # 从门洞穿过：最后一扇门算完赛（式 10 里过门和完赛都是 +10）
                    if self.target_index == len(self.gates) - 1:
                        info["success"] = True
                        reward, done = REWARD_FINISH, True
                    else:
                        self.target_index += 1
                        reward = REWARD_GATE
                elif max(abs(u), abs(w)) <= half + GATE_FRAME_WIDTH:
                    # 交点落在门框带内：撞门框
                    info["crashed"] = True
                    reward, done = REWARD_COLLISION, True
                # 从门框外飞过既不判撞也不判过，按普通步算进度
            if reward is None:
                # 3) 普通一步：朝门心的距离减少量 - b * |omega|（式 10 第 4 行）
                dist_prev = np.linalg.norm(gate.center - prev_pos)
                dist_cur = np.linalg.norm(gate.center - pos)
                reward = dist_prev - dist_cur - B_RATE_PENALTY * np.linalg.norm(omega)
                done = self.steps + 1 >= MAX_STEPS
                info["truncated"] = done

        self._state = next_state
        self.steps += 1
        return self._obs(), float(reward), bool(done), info
