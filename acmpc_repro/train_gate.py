"""穿门竞速的 PPO 训练脚本（AC-MPC 与 AC-MLP 共用，在仓库根目录下运行）。

为什么不直接 call 仓库里的 PPO.learn：fork 的 stable-baselines3 只改了
BasePolicy.predict 和 ActorCriticPolicy.forward / evaluate_actions，让它们多收一个
10 维真实状态 states，但 collect_rollouts / ppo.train 都没有把 states 传下去，
直接学 PPO.learn 会报 TypeError。所以这里用不到 100 行自己写 PPO 循环，
仍然调用 fork 的两个策略类，AC-MPC 的梯度照样从动作穿过 mpc.pytorch 回到策略网络。

论文 Table II 超参都写在下面的常量里；考虑到显存限制，
只用 1 个环境、每次更新 250 步、mini-batch 250（论文是 100 环境 × 250 步）。

断点续训：训练中每 RESUME_EVERY_UPDATES 次更新把权重、优化器状态、观测归一化统计、
步数和随机数状态覆盖写到 RESUME_PATH。程序中断后重新运行会自动读它接着跑；
想从头训练，删掉 RESUME_PATH 即可（或把 RESUME_EVERY_UPDATES 设 0）。
"""
import csv
import os
import sys
import time
from collections import deque

# acmpc_repro/ 在仓库根下，加进路径才能 import 仓库自带的包
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

from acmpc_repro import policy_helpers
from acmpc_repro.gate_racing_env import GateRacingEnv, OBS_DIM, INIT_CUBE_TRAIN

# ---- 实验配置 ----
POLICY = "mpc"              # "mpc" = AC-MPC，改 "mlp" 训练 AC-MLP 基线
TRACK = "horizontal"        # "horizontal" 或 "vertical"
SEED = 0
TOTAL_STEPS = 100_000     # 总环境步数
OUT_PATH = "results/models/%s_%s.pt" % (POLICY, TRACK)         # 最新 / 最终模型
LOG_PATH = "results/train_%s_%s.csv" % (POLICY, TRACK)         # 每个更新一行
RESUME_PATH = "results/models/%s_%s_resume.pt" % (POLICY, TRACK)   # 断点文件（单个文件，反复覆盖）
RESUME_EVERY_UPDATES = 20   # 每多少次更新写一次断点；0 = 不用断点；存在断点文件就自动续训
SAVE_EVERY_UPDATES = 500    # 每多少次更新存一次模型快照（同时覆盖 OUT_PATH）；0 = 只在结束时存
CKPT_DIR = "results/models/ckpt"   # 快照目录，文件名 <policy>_<track>_upd00500.pt，可逐个拿来 eval_gate 挑选

# ---- PPO 超参（论文 Table II）----
GAMMA = 0.98                # 折扣
GAE_LAMBDA = 0.95           # GAE 的 lambda
N_STEPS = 250               # 每次更新采 250 步（论文 Steps per update）
BATCH_SIZE = 250            # mini-batch 大小（论文 25 000 = 100 环境 × 250）
N_EPOCHS = 10               # 每次更新在数据上训 10 遍
CLIP_RANGE = 0.2            # PPO 裁剪范围
LR_START, LR_END = 3e-4, 1e-5   # 学习率按总进度线性衰减
ENT_COEF = 0.001            # 熵奖励系数
VF_COEF = 0.5               # 价值损失系数
MAX_GRAD_NORM = 0.5         # 梯度裁剪阈值


class RunningMeanStd:
    """观测的在线均值和方差（Chan 合并公式），用于观测归一化。

    每来一个新观测就更新一次统计量，不用存历史全部观测：
    用旧样本数把旧均值/方差和新样本的均值/方差加权合并起来。
    """

    def __init__(self, shape):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4       # 给小初值，避免最开始除以 0

    def update(self, x):
        batch_mean, batch_var = x.mean(axis=0), x.var(axis=0)
        total = self.count + 1
        delta = batch_mean - self.mean
        self.mean = self.mean + delta / total
        self.var = (self.var * self.count + batch_var
                    + delta * delta * self.count / total) / total
        self.count = total


def collect_rollout(policy, env, rms, obs_raw, ep_ret, ep_len, n_steps, device):
    """用当前策略采样 n_steps 步，返回 GAE 需要的缓冲区、末状态价值和已结束回合的统计。"""
    obs_buf = np.zeros((n_steps, OBS_DIM), dtype=np.float32)     # 归一化后的观测（网络输入）
    state_buf = np.zeros((n_steps, 10), dtype=np.float32)       # 真实状态（给 MPC 和 critic 前向）
    act_buf = np.zeros((n_steps, 4), dtype=np.float32)          # 策略采样出的动作（未裁剪）
    rew_buf = np.zeros(n_steps, dtype=np.float32)
    done_buf = np.zeros(n_steps, dtype=np.float32)
    val_buf = np.zeros(n_steps, dtype=np.float32)               # 旧策略给的 V(s_t)
    logp_buf = np.zeros(n_steps, dtype=np.float32)              # 旧策略给的 log π(a_t|s_t)
    finished = []                                               # 本次采样里结束的回合 (回报, 步数, 是否成功)

    for t in range(n_steps):
        state_raw = env.state()
        rms.update(obs_raw[None, :])
        obs_n = policy_helpers.normalize_obs(obs_raw, rms.mean, rms.var)

        obs_t = torch.as_tensor(obs_n, device=device).unsqueeze(0)
        state_t = torch.as_tensor(state_raw.copy(), device=device).unsqueeze(0)
        with torch.no_grad():
            # policy(obs, states)：AC-MPC 走 MLP → 代价 → 可微 MPC → 归一化动作 → 高斯分布采样；
            # 返回采样动作、状态价值和 log_prob
            action_t, value_t, logp_t = policy(obs_t, state_t)
        action = action_t[0].cpu().numpy()

        next_obs, reward, done, info = env.step(action)

        obs_buf[t] = obs_n
        state_buf[t] = state_raw
        act_buf[t] = action
        rew_buf[t] = reward
        done_buf[t] = float(done)
        val_buf[t] = float(value_t.item())
        logp_buf[t] = float(logp_t.item())

        ep_ret += reward
        ep_len += 1
        if done:
            finished.append((ep_ret, ep_len, float(info["success"])))
            ep_ret, ep_len = 0.0, 0
            obs_raw = env.reset()
        else:
            obs_raw = next_obs

    # GAE 的末端价值：最后一步若已结束，后面没有回报，记 0；否则用 V(末观测)
    last_value = 0.0
    if not done_buf[-1]:
        last_obs = policy_helpers.normalize_obs(obs_raw, rms.mean, rms.var)
        last_t = torch.as_tensor(last_obs, device=device).unsqueeze(0)
        with torch.no_grad():
            last_value = float(policy.predict_values(last_t).item())

    buffers = (obs_buf, state_buf, act_buf, rew_buf, done_buf, val_buf, logp_buf)
    return buffers, last_value, obs_raw, ep_ret, ep_len, finished


def compute_gae(rew, val, done, last_value):
    """按 GAE(λ) 从后往前算优势，回报 = 优势 + V(s)。"""
    n = len(rew)
    adv = np.zeros(n, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(n)):
        not_done = 1.0 - done[t]
        next_val = last_value if t == n - 1 else val[t + 1]
        delta = rew[t] + GAMMA * next_val * not_done - val[t]
        gae = delta + GAMMA * GAE_LAMBDA * not_done * gae
        adv[t] = gae
    return adv, adv + val


def ppo_update(policy, buffers, adv, ret, lr, device):
    """做 N_EPOCHS 轮 PPO-clip 更新，返回平均策略损失、价值损失、熵。"""
    obs_buf, state_buf, act_buf, _, _, _, logp_buf = buffers
    policy.set_training_mode(True)
    for group in policy.optimizer.param_groups:     # 写入按进度衰减后的学习率
        group["lr"] = lr

    # 全部 rollout 数据一次搬上设备；每轮随机打乱后按 BATCH_SIZE 切块
    obs_t = torch.as_tensor(obs_buf, device=device)
    state_t = torch.as_tensor(state_buf, device=device)
    act_t = torch.as_tensor(act_buf, device=device)
    logp_t = torch.as_tensor(logp_buf, device=device)
    adv_t = torch.as_tensor(adv, device=device)
    ret_t = torch.as_tensor(ret, device=device)

    pg_losses, vf_losses, ents = [], [], []
    n = len(obs_t)
    for _ in range(N_EPOCHS):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            # evaluate_actions 会把动作重新送进策略（AC-MPC 要再解一次 MPC）并保留梯度，
            # 同时给出新的 log_prob、价值和熵
            values, log_prob, entropy = policy.evaluate_actions(obs_t[idx], act_t[idx], state_t[idx])
            values = values.flatten()

            a = adv_t[idx]
            a = (a - a.mean()) / (a.std() + 1e-8)          # 优势批内标准化
            ratio = torch.exp(log_prob - logp_t[idx])        # 新旧策略概率比
            surr1 = a * ratio
            surr2 = a * torch.clamp(ratio, 1.0 - CLIP_RANGE, 1.0 + CLIP_RANGE)
            pg_loss = -torch.min(surr1, surr2).mean()        # PPO 裁剪目标
            vf_loss = ((values - ret_t[idx]) ** 2).mean()    # 价值回归
            loss = pg_loss - ENT_COEF * entropy.mean() + VF_COEF * vf_loss

            policy.optimizer.zero_grad()
            loss.backward()                                  # 梯度经 MPC 反传到策略网络
            torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
            policy.optimizer.step()

            pg_losses.append(pg_loss.item())
            vf_losses.append(vf_loss.item())
            ents.append(entropy.mean().item())

    return float(np.mean(pg_losses)), float(np.mean(vf_losses)), float(np.mean(ents))


def save_resume(policy, rms, total_steps, update):
    """写断点文件（覆盖同一个文件）：重启后能从这次更新之后接着跑。"""
    torch.save({
        "policy": policy.state_dict(),
        "optimizer": policy.optimizer.state_dict(),          # Adam 一二阶动量
        "obs_mean": rms.mean, "obs_var": rms.var, "obs_count": rms.count,   # 观测归一化统计
        "total_steps": total_steps,
        "update": update,
        "rng": torch.get_rng_state(),                        # CPU 随机数状态（动作采样与打乱）
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }, RESUME_PATH)


def trim_log(path, last_update):
    """续训时删掉日志里断点之后的行（那段轨迹要重跑）；文件存在则返回 True 表示可追加。"""
    if not os.path.exists(path):
        return False
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    keep = rows[:1] + [r for r in rows[1:] if r and int(r[0]) <= last_update]
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(keep)
    return True


def main():
    # 策略内部的 CustomNetwork 按 cuda 可用性选设备，这里保持一致
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resumed = RESUME_EVERY_UPDATES > 0 and os.path.exists(RESUME_PATH)
    if not resumed:
        torch.manual_seed(SEED)     # 只有从头训练才播种；续训从断点文件恢复随机数状态

    env = GateRacingEnv(TRACK, init_cube_size=INIT_CUBE_TRAIN)
    policy = policy_helpers.make_policy(POLICY, env)

    rms = RunningMeanStd(OBS_DIM)
    total_steps, update = 0, 0
    if resumed:
        ck = torch.load(RESUME_PATH, map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["policy"])
        policy.optimizer.load_state_dict(ck["optimizer"])
        rms.mean, rms.var, rms.count = ck["obs_mean"], ck["obs_var"], ck["obs_count"]
        total_steps, update = ck["total_steps"], ck["update"]
        torch.set_rng_state(ck["rng"])
        if ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])

    print("policy=%s track=%s device=%s ACMPC_T=%s total_steps=%d resume=%s"
          % (POLICY, TRACK, device, os.environ["ACMPC_T"], TOTAL_STEPS,
             ("update %d" % update) if resumed else "no"))

    # 中断时正在跑的回合不保留，从新回合开始；起点采样按更新号播种，续训后不会重复旧起点
    env.seed(SEED + update)
    obs_raw = env.reset()
    ep_ret, ep_len = 0.0, 0
    recent_ret, recent_len, recent_succ = deque(maxlen=20), deque(maxlen=20), deque(maxlen=20)

    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    log_append = trim_log(LOG_PATH, update) if resumed else False
    log_file = open(LOG_PATH, "a" if log_append else "w", newline="")
    writer = csv.writer(log_file)
    if not log_append:
        writer.writerow(["update", "steps", "lr", "return", "ep_len", "success",
                         "pg_loss", "vf_loss", "entropy", "seconds"])

    while total_steps < TOTAL_STEPS:
        update += 1
        t0 = time.perf_counter()
        n_steps = min(N_STEPS, TOTAL_STEPS - total_steps)

        buffers, last_value, obs_raw, ep_ret, ep_len, finished = collect_rollout(
            policy, env, rms, obs_raw, ep_ret, ep_len, n_steps, device)
        total_steps += n_steps

        adv, ret = compute_gae(buffers[3], buffers[5], buffers[4], last_value)
        lr = LR_START + (LR_END - LR_START) * total_steps / TOTAL_STEPS   # 线性衰减
        pg_loss, vf_loss, entropy = ppo_update(policy, buffers, adv, ret, lr, device)

        # 最近 20 个已结束回合的平均回报、平均步数、成功率，用来观察训练趋势
        for ret_i, len_i, succ_i in finished:
            recent_ret.append(ret_i)
            recent_len.append(len_i)
            recent_succ.append(succ_i)
        mean_ret = np.mean(recent_ret) if recent_ret else 0.0
        mean_len = np.mean(recent_len) if recent_len else 0.0
        succ = np.mean(recent_succ) if recent_succ else 0.0
        elapsed = time.perf_counter() - t0

        print("upd %3d | steps %5d | ret %7.2f | len %5.1f | succ %.2f | "
              "pg %+.3f | vf %.3f | ent %.2f | %.1fs"
              % (update, total_steps, mean_ret, mean_len, succ, pg_loss, vf_loss, entropy, elapsed))
        writer.writerow([update, total_steps, "%.3g" % lr, "%.2f" % mean_ret,
                         "%.1f" % mean_len, "%.2f" % succ, "%.4f" % pg_loss,
                         "%.4f" % vf_loss, "%.4f" % entropy, "%.1f" % elapsed])
        log_file.flush()

        # 断点：覆盖写同一个文件（约 10 MB），此后中断重启都从这次更新之后接着跑
        if RESUME_EVERY_UPDATES > 0 and update % RESUME_EVERY_UPDATES == 0:
            save_resume(policy, rms, total_steps, update)

        # 每 SAVE_EVERY_UPDATES 次更新落一次盘：覆盖最新模型，并另存带更新号的快照
        if SAVE_EVERY_UPDATES > 0 and update % SAVE_EVERY_UPDATES == 0:
            policy_helpers.save_policy(OUT_PATH, policy, POLICY, rms.mean, rms.var)
            ckpt_path = os.path.join(CKPT_DIR, "%s_%s_upd%05d.pt" % (POLICY, TRACK, update))
            policy_helpers.save_policy(ckpt_path, policy, POLICY, rms.mean, rms.var)
            print("saved ckpt:", ckpt_path)

    log_file.close()
    policy_helpers.save_policy(OUT_PATH, policy, POLICY, rms.mean, rms.var)
    save_resume(policy, rms, total_steps, update)   # 结束时也落一次断点，之后调大 TOTAL_STEPS 可接着延长训练
    print("saved model:", OUT_PATH)
    print("saved log:  ", LOG_PATH)


if __name__ == "__main__":
    main()
