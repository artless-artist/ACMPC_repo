"""构造、保存、加载两个策略：AC-MPC（MlpMpcPolicy）与 AC-MLP（MlpOnlyPolicy）。

训练在 train_gate.py，评估在 eval_gate.py，两边共用这里的构造和观测归一化。
论文 Table II：初始 log-std，AC-MPC 为 -1.2，AC-MLP 为 -0.5。
可微 MPC 的预测时域 T 由环境变量 ACMPC_T 决定（仓库策略构造时读取），默认 2。
"""
import os

# CustomNetwork.__init__ 里直接 os.environ["ACMPC_T"]，所以必须在 import 策略前设好
os.environ.setdefault("ACMPC_T", "2")

import torch

from training_modules.mlp_mpc_policy import MlpMpcPolicy
from training_modules.mlp_only_policy import MlpOnlyPolicy

POLICY_CLASSES = {"mpc": MlpMpcPolicy, "mlp": MlpOnlyPolicy}
LOG_STD_INIT = {"mpc": -1.2, "mlp": -0.5}
INIT_LR = 3e-4                 # 构造策略时优化器的初始 lr，训练循环再按进度衰减


def make_policy(kind, env):
    """按 kind（"mpc" / "mlp"）构造策略，并放到与 CustomNetwork 相同的设备上。"""
    policy = POLICY_CLASSES[kind](
        env.observation_space,
        env.action_space,
        lr_schedule=lambda progress_remaining: INIT_LR,
        log_std_init=LOG_STD_INIT[kind],
    )
    # CustomNetwork 内部自己按 torch.cuda.is_available() 选 cuda/cpu，策略本体要跟它一致
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy.to(torch.device(device))
    return policy


def normalize_obs(obs, mean, var):
    """按训练期统计的均值和方差做观测归一化（论文 §IV-A 要求归一化观测）。"""
    return ((obs - mean) / (var ** 0.5 + 1e-8)).astype("float32")


def save_policy(path, policy, kind, mean, var):
    """保存策略权重、kind 和观测均值方差到一个 .pt 文件。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "kind": kind,
        "state_dict": policy.state_dict(),
        "obs_mean": mean,
        "obs_var": var,
    }, path)


def load_policy(path, env):
    """读回 save_policy 写的文件，返回 (policy, obs_mean, obs_var)。"""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    policy = make_policy(ckpt["kind"], env)
    policy.load_state_dict(ckpt["state_dict"])
    policy.set_training_mode(False)
    return policy, ckpt["obs_mean"], ckpt["obs_var"]
