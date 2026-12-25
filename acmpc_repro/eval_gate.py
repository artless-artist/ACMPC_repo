"""穿门竞速评估：在评估起点立方内多跑若干回合，统计成功率和成功回合的平均速度。

用法：在仓库根目录下先改下面几行配置，再 python acmpc_repro/eval_gate.py。
评估口径来自论文 §V-C：起点在名义起点周围 3 m 立方内均匀采样；
成功回合的速度按 飞行路程 / 用时 算再对回合取平均（论文没给平均速度公式，这里自定）。
"""
import os
import sys

# acmpc_repro/ 在仓库根下，加进路径才能 import 仓库自带的包
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from acmpc_repro import policy_helpers
from acmpc_repro.gate_racing_env import GateRacingEnv, INIT_CUBE_EVAL

# ---- 评估配置：直接改这里 ----
MODEL_PATH = "results/models/mpc_horizontal.pt"   # train_gate.py 保存的 .pt
TRACK = "horizontal"                              # "horizontal" 或 "vertical"
EPISODES = 100                                    # 论文每个控制器跑 10 000 次，按本机速度自行调
INIT_CUBE = INIT_CUBE_EVAL                        # 3.0 m，论文评估起点立方
SEED = 0
WIND_Y = 0.0                                      # 沿 y 的常值外力 N，论文阵风 11.5 N，0 表示无风


def run_episode(policy, env, mean, var):
    """跑一个回合，返回 (是否完赛, 飞行路程 m, 用时 s)。"""
    obs = policy_helpers.normalize_obs(env.reset(), mean, var)
    prev_pos = env.state()[0:3].astype(np.float64)
    path, done = 0.0, False
    while not done:
        # fork 的 predict 必须传第二个参数 drone_state（真实状态），不能只给观测
        action, _ = policy.predict(obs, env.state(), deterministic=True)
        obs, _, done, info = env.step(action)
        obs = policy_helpers.normalize_obs(obs, mean, var)
        pos = env.state()[0:3].astype(np.float64)
        path += float(np.linalg.norm(pos - prev_pos))
        prev_pos = pos
    return bool(info["success"]), path, env.steps * env.dt


def main():
    wind = None if WIND_Y == 0.0 else [0.0, WIND_Y, 0.0]
    env = GateRacingEnv(TRACK, init_cube_size=INIT_CUBE, wind_force=wind)
    env.seed(SEED)
    policy, mean, var = policy_helpers.load_policy(MODEL_PATH, env)

    successes, speeds = 0, []
    for _ in range(EPISODES):
        ok, path, elapsed = run_episode(policy, env, mean, var)
        if ok:
            successes += 1
            speeds.append(path / elapsed)

    print("track=%s episodes=%d cube=%.1f m wind_y=%.1f N"
          % (TRACK, EPISODES, INIT_CUBE, WIND_Y))
    print("success rate: %.1f%% (%d/%d)" % (100.0 * successes / EPISODES, successes, EPISODES))
    print("mean speed (successful episodes): %.2f m/s"
          % (np.mean(speeds) if speeds else float("nan")))


if __name__ == "__main__":
    main()
