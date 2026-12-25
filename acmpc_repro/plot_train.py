"""把训练日志（results/train_*.csv）画成趋势图，用来判断训练有没有在学。

日志是 train_gate.py 每次更新写的一行，列包括：
  update, steps, lr, return, ep_len, success, pg_loss, vf_loss, entropy, seconds
本脚本读入后画成 2×4 的子图并保存成 PNG
要换日志文件或修改平滑窗口，改下面配置里的常量。
"""
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")            # 无显示环境（WSL / 服务器）也能保存图片
import matplotlib.pyplot as plt

# ---- 配置：直接改这里 ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(BASE_DIR, "results/train_mpc_horizontal.csv")
OUT_PATH = os.path.join(BASE_DIR, "results/train_mpc_horizontal.png")
SMOOTH = 5                       # 滑动平均窗口（更新次数）；日志行数很少时可改小或设 1

# 每个子图：日志列名、标题、y 轴标签（英文标题避免 WSL 缺中文字体时显示方块）
PANELS = [
    ("return", "Episode return (last 20 episodes)", "return"),
    ("ep_len", "Episode length (last 20 episodes)", "steps"),
    ("success", "Success rate (last 20 episodes)", "rate"),
    ("lr", "Learning rate", "lr"),
    ("pg_loss", "PPO policy loss", "loss"),
    ("vf_loss", "Value loss", "loss"),
    ("entropy", "Policy entropy", "entropy"),
    ("seconds", "Time per update", "s"),
]


def load_log(path):
    """读 CSV，返回 {列名: numpy 数组}，所有列转成 float。"""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    cols = {}
    for key in rows[0].keys():
        cols[key] = np.array([float(r[key]) for r in rows], dtype=np.float64)
    return cols


def moving_average(y, window):
    """长度 window 的滑动平均；样本不足窗口时用窗口内的前缀平均，保证每个点都有值。"""
    out = np.empty_like(y)
    for i in range(len(y)):
        lo = max(0, i - window + 1)
        out[i] = y[lo:i + 1].mean()
    return out


def main():
    data = load_log(LOG_PATH)
    steps = data["steps"]

    fig, axes = plt.subplots(2, 4, figsize=(18, 7))
    for ax, (col, title, ylabel) in zip(axes.flat, PANELS):
        y = data[col]
        ax.plot(steps, y, color="tab:blue", alpha=0.35, lw=1)      # 原始值（浅色细线）
        if SMOOTH > 1:
            ax.plot(steps, moving_average(y, SMOOTH), color="tab:blue", lw=1.8)  # 滑动平均
        ax.set_title(title)
        ax.set_xlabel("environment steps")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)

    fig.suptitle(os.path.basename(LOG_PATH) + "  (%d updates, smoothing=%d)"
                 % (len(steps), SMOOTH))
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=150)
    print("saved figure:", OUT_PATH)


if __name__ == "__main__":
    main()
