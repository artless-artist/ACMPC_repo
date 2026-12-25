"""穿门环境自检：核对论文设置，并验证动力学、观测、奖励是否真的按预期生效
"""
import os
import sys

# acmpc_repro/ 在仓库根下，加进路径才能 import 仓库自带的包
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from acmpc_repro import gate_racing_env as gre
from acmpc_repro.gate_racing_env import GateRacingEnv, OBS_DIM, INIT_CUBE_TRAIN, INIT_CUBE_EVAL

G = 9.8066        # 重力加速度大小，与 DroneDx.g 一致
HOVER_POS = (0.0, 0.0, 5.0)


def check(name, cond, detail=""):
    """断言 cond，通过就打印一行 OK 和实测数值。"""
    if not cond:
        raise AssertionError("FAILED: %s | %s" % (name, detail))
    print("OK   %-46s %s" % (name, detail))


def hover_action(env):
    """能抵消重力的归一化动作：a[0] 对应的推力 = m*g，角速度给 0。"""
    a0 = (G - env.force_mean) / env.force_std
    return np.array([a0, 0.0, 0.0, 0.0], dtype=np.float32)


def set_case(env, pos, vel=(0.0, 0.0, 0.0), target=0, quat=(1.0, 0.0, 0.0, 0.0), steps=0):
    """手动把环境放到指定状态（位置、速度、姿态、目标门、已走步数），便于构造场景。"""
    env.set_state(np.array(list(pos) + list(quat) + list(vel), dtype=np.float64))
    env.target_index = target
    env.steps = steps


def rollout(env, pos, action, steps, vel=(0.0, 0.0, 0.0)):
    """从 pos 出发连续执行同一动作 steps 步（结束则提前停），返回末状态和最后一步输出。"""
    set_case(env, pos, vel)
    for _ in range(steps):
        _, reward, done, info = env.step(np.asarray(action, dtype=np.float32))
        if done:
            break
    return env.state().copy(), reward, done, info


def test_parameters(env):
    print("\n[1] 参数核对")
    dx = env.dx
    check("mass 0.752 kg / dt 0.02 s", abs(dx.mass - 0.752) < 1e-9 and abs(dx.dt - 0.02) < 1e-12,
          "m=%.3f dt=%.3f" % (dx.mass, dx.dt))
    check("state 10 维 / ctrl 4 维", dx.n_state == 10 and dx.n_ctrl == 4)
    check("thrust_max 8.5 N/电机 -> 总 34 N",
          abs(dx.thrust_max - 8.5) < 1e-9 and abs(env.thrust_max_total - 34.0) < 1e-9)
    check("omega_max [10, 10, 4]", np.allclose(env.omega_max, [10.0, 10.0, 4.0]))
    # 论文式 (10) 奖励常数、G = 2、观测维度 36、回合上限 500 步 = 10 s
    check("reward -10 / +10 / +10, b = 0.01",
          (gre.REWARD_COLLISION, gre.REWARD_GATE, gre.REWARD_FINISH) == (-10.0, 10.0, 10.0)
          and gre.B_RATE_PENALTY == 0.01)
    check("G = 2, obs 36 维, 训练/评估起点 1 m / 3 m",
          gre.N_FUTURE_GATES == 2 and OBS_DIM == 36
          and INIT_CUBE_TRAIN == 1.0 and INIT_CUBE_EVAL == 3.0)
    check("MAX_STEPS 500 = 10 s", gre.MAX_STEPS == 500 and abs(gre.MAX_STEPS * dx.dt - 10.0) < 1e-9)
    check("space: obs (36,), act [-1, 1]^4",
          env.observation_space.shape == (OBS_DIM,) and env.action_space.shape == (4,))


def test_action(env):
    print("\n[2] 动作归一化与限幅")
    ctrl = env.action_to_control([-1.0, 0, 0, 0])
    check("a[0] = -1 -> 0 N", abs(ctrl[0]) < 1e-6)
    ctrl = env.action_to_control([1.0, 0, 0, 0])
    check("a[0] = +1 -> 34 N", abs(ctrl[0] - 34.0) < 1e-4)
    ctrl = env.action_to_control([hover_action(env)[0], 0, 0, 0])
    check("悬停动作推力 = m*g", abs(ctrl[0] - env.mass * G) < 1e-3, "thrust=%.3f N" % ctrl[0])
    ctrl = env.action_to_control([0.0, 1.0, -1.0, 1.0])
    check("a[1:4] * omega_max", np.allclose(ctrl[1:4], [10.0, -10.0, 4.0]))
    # 超出 [-1, 1] 的动作先裁剪再换算，结果应与裁剪后的动作一致
    check("动作先裁剪到 [-1, 1]",
          np.allclose(env.action_to_control([2.0, 3.0, -3.0, 3.0]),
                      env.action_to_control([1.0, 1.0, -1.0, 1.0])))


def test_dynamics(env):
    print("\n[3] 动力学方向（固定动作推 10~25 步看位移）")
    a = hover_action(env)

    s, *_ = rollout(env, HOVER_POS, a, 25)
    check("悬停 25 步：位置和速度不变",
          abs(s[2] - 5.0) < 1e-3 and np.linalg.norm(s[7:10]) < 1e-3,
          "z=%.4f |v|=%.4f" % (s[2], np.linalg.norm(s[7:10])))
    s, *_ = rollout(env, HOVER_POS, [-1.0, 0, 0, 0], 25)
    check("零推力：自由落体", s[2] < 4.5 and s[9] < -2.0, "z=%.2f vz=%.2f" % (s[2], s[9]))
    s, *_ = rollout(env, HOVER_POS, [1.0, 0, 0, 0], 15)
    check("满推力：上升", s[2] > 5.5 and s[9] > 5.0, "z=%.2f vz=%.2f" % (s[2], s[9]))
    # 俯仰 +（绕机体 y 轴）机头向下，推力朝世界 +x；滚转 +（绕机体 x 轴）右倾，推力朝 -y
    s, *_ = rollout(env, HOVER_POS, [a[0], 0.0, 0.2, 0.0], 10)
    check("俯仰 +：机头低、向 +x 加速", s[5] > 0.05 and s[7] > 0.05,
          "q_y=%.3f v_x=%.3f" % (s[5], s[7]))
    s, *_ = rollout(env, HOVER_POS, [a[0], 0.2, 0.0, 0.0], 10)
    check("滚转 +：右倾、向 -y 加速", s[4] > 0.05 and s[8] < -0.05,
          "q_x=%.3f v_y=%.3f" % (s[4], s[8]))
    s, *_ = rollout(env, HOVER_POS, [a[0], 0.0, 0.0, 0.25], 10)
    check("偏航 +：只转向、水平速度约 0", s[6] > 0.05 and abs(s[7]) < 1e-3 and abs(s[8]) < 1e-3,
          "q_z=%.3f" % s[6])


def test_observation(env):
    print("\n[4] 观测拼接与坐标系")
    a = hover_action(env)
    env.seed(1)
    env.reset()
    state = env.state()
    obs = env._obs()

    check("观测 36 维 float32", obs.shape == (OBS_DIM,) and obs.dtype == np.float32)
    # obs[0:12] = [v(3), R 按行展开(9)]
    check("obs[0:3] = v", np.allclose(obs[0:3], state[7:10], atol=1e-6))
    check("obs[3:12] = R 按行展开",
          np.allclose(obs[3:12], gre.quat_to_rotmat(state[3:7]).reshape(-1), atol=1e-5))
    # obs[12:36] = 当前目标门与下一扇门四角点相对机体位置
    for k in range(gre.N_FUTURE_GATES):
        expect = (env.gates[k].corners() - state[0:3]).reshape(-1)
        check("obs 第 %d 块 = 门 %d 角点 - p" % (k, k),
              np.allclose(obs[12 + 12 * k:24 + 12 * k], expect, atol=1e-4))

    # 倾斜 45°：R 给出的机体 z 轴方向应等于 DroneDx 算出的受力方向（一步解析解验证）
    ang = np.deg2rad(45.0)
    q45 = [np.cos(ang / 2), 0.0, np.sin(ang / 2), 0.0]
    set_case(env, HOVER_POS, quat=q45)
    env.step(a)
    rot = gre.quat_to_rotmat(np.array(q45))
    expect_v = env.dt * (G * (rot @ np.array([0.0, 0.0, 1.0])) + np.array([0.0, 0.0, -G]))
    check("倾斜 45°：R 的推力方向与 DroneDx 一致",
          np.allclose(env.state()[7:10], expect_v, atol=1e-3))

    # 从第一扇门穿过后：目标门 0 -> 1，观测块换成门 1 和门 2
    set_case(env, (4.99, 0.0, 5.0), (2.0, 0.0, 0.0))
    obs, *_ = env.step(a)
    p = env.state()[0:3]
    check("过门后观测块切换为门 1、门 2",
          env.target_index == 1
          and np.allclose(obs[12:24], (env.gates[1].corners() - p).reshape(-1), atol=1e-4)
          and np.allclose(obs[24:36], (env.gates[2].corners() - p).reshape(-1), atol=1e-4))
    # 最后一门做目标时后面没有门，第二块补 0
    set_case(env, (12.0, 0.0, 5.0), target=2)
    obs, *_ = env.step(a)
    check("最后一门时第二块补 0", np.allclose(obs[24:36], 0.0))


def test_rewards(env):
    print("\n[5] 奖励与终止（论文式 10）")
    a = hover_action(env)

    set_case(env, (4.99, 0.0, 5.0), (2.0, 0.0, 0.0))
    _, r, done, info = env.step(a)
    check("穿门洞：+10、目标门前进、不结束",
          r == 10.0 and not done and env.target_index == 1)

    set_case(env, (4.99, 0.85, 5.0), (2.0, 0.0, 0.0))       # y=0.85 落在门框带 (0.75, 1.0] 内
    _, r, done, info = env.step(a)
    check("撞门框：-10、crashed、结束", r == -10.0 and done and info["crashed"])

    set_case(env, (4.99, 1.3, 5.0), (2.0, 0.0, 0.0))        # 从门框外侧飞过
    _, r, done, info = env.step(a)
    check("门框外飞过：不判门不判撞、按普通步算进度",
          not done and not info["crashed"] and env.target_index == 0 and -0.1 < r < 0.0)

    set_case(env, (12.99, 0.0, 5.0), (2.0, 0.0, 0.0), target=2)
    _, r, done, info = env.step(a)
    check("穿最后一门：+10、success、结束", r == 10.0 and done and info["success"])

    set_case(env, (0.0, 0.0, 0.4))                           # 低于地面边界 0.5
    _, r, done, info = env.step(a)
    check("触地/出界：-10、crashed、结束", r == -10.0 and done and info["crashed"])

    set_case(env, HOVER_POS, steps=gre.MAX_STEPS - 1)
    _, r, done, info = env.step(a)
    check("第 500 步超时：结束、truncated、不算撞",
          done and info["truncated"] and not info["crashed"] and env.steps == gre.MAX_STEPS)

    # 普通步：朝门心的距离减少量 - 0.01 * |omega|；wz 动作 0.25 对应 omega = 1 rad/s
    set_case(env, HOVER_POS)
    _, r, done, _ = env.step(np.array([a[0], 0.0, 0.0, 0.25], dtype=np.float32))
    expect = (np.linalg.norm(env.gates[0].center - np.array(HOVER_POS))
              - np.linalg.norm(env.gates[0].center - env.state()[0:3]) - 0.01 * 1.0)
    check("普通步奖励 = 进度 - 0.01*|omega|", abs(r - expect) < 1e-5, "r=%.5f" % r)


def test_wind_and_reset():
    print("\n[6] 风扰与起点采样")
    env = GateRacingEnv("horizontal", wind_force=[0.0, 11.5, 0.0])
    env.seed(0)
    env.reset()
    set_case(env, HOVER_POS)
    env.step(hover_action(env))
    expect = 11.5 / env.mass * env.dt
    check("11.5 N 风：单步 dv_y = F/m*dt", abs(env.state()[8] - expect) < 1e-5,
          "vy=%.4f" % env.state()[8])

    # 训练 1 m 立方、评估 3 m 立方：采样偏移不超过半边长且确实在动，初始姿态水平、速度 0
    for cube in (INIT_CUBE_TRAIN, INIT_CUBE_EVAL):
        env = GateRacingEnv("horizontal", init_cube_size=cube)
        env.seed(1)
        offs = []
        for _ in range(200):
            env.reset()
            s = env.state()
            offs.append(s[0:3] - env.start)
            assert np.allclose(s[3:7], [1, 0, 0, 0]) and np.allclose(s[7:10], 0)
        offs = np.array(offs)
        check("起点立方 %.1f m：偏移在半边长内且随机" % cube,
              np.abs(offs).max() <= cube / 2 + 1e-9 and np.abs(offs).max() > cube / 4,
              "max=%.3f" % np.abs(offs).max())


def test_random_rollout():
    print("\n[7] 随机动作 300 步数值稳定")
    env = GateRacingEnv("horizontal")
    env.seed(123)
    env.reset()
    rng = np.random.RandomState(0)
    max_q_err = 0.0
    for _ in range(300):
        obs, r, done, _ = env.step(rng.uniform(-1, 1, 4).astype(np.float32))
        assert np.isfinite(obs).all() and np.isfinite(r)
        max_q_err = max(max_q_err, abs(np.linalg.norm(env.state()[3:7]) - 1.0))
        if done:
            env.reset()
    check("观测/奖励有限、四元数模长保持 1", max_q_err < 1e-4, "max error=%.2e" % max_q_err)


def main():
    env = GateRacingEnv("horizontal")
    env.seed(0)
    test_parameters(env)
    test_action(env)
    test_dynamics(env)
    test_observation(env)
    test_rewards(env)
    test_wind_and_reset()
    test_random_rollout()
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
