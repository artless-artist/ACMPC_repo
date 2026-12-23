"""论文仓库环境自检：确认依赖、维度、接口签名与论文一致

在 acmpc_public 仓库根目录下运行

这一段只做只读检查，不训练、不下载
"""
import os
import sys

# 策略源码里读这个环境变量决定预测时域；不设会直接 KeyError。
# 论文的竞速任务用 N=2，这里先按论文设置。
os.environ.setdefault("ACMPC_T", "2")

# 自建脚本放在仓库根目录的 acmpc_repro 下；仓库源码按包名导入
# （from diff_mpc_drones import ...），所以要把仓库根目录加入搜索路径。
# 本文件位于 <仓库根>/acmpc_repro/check_modules.py，向上两层就是仓库根。
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)


def check_imports():
    """逐个 import，把失败原因打到终端，避免一处失败看不清是哪一步。"""
    names = ["torch", "mpc", "gym", "stable_baselines3"]
    for name in names:
        try:
            module = __import__(name, fromlist=["*"])
            version = getattr(module, "__version__", "no __version__")
            print("OK   import %-22s %s" % (name, version))
        except Exception as exc:
            print("FAIL import %-22s %s: %s" % (name, type(exc).__name__, exc))


def check_drone():
    """核对动力学维度与常量。这些数字写在 drone.py 的 DroneDx.__init__ 里。"""
    from diff_mpc_drones import drone

    dx = drone.DroneDx(device="cpu")
    expect = {
        "n_state": 10,       # 位置 3 + 四元数 4 + 速度 3
        "n_ctrl": 4,         # 总推力 1 + 三轴体角速度 3
        "mass": 0.752,       # kg
        "dt": 0.02,          # s，控制频率 50 Hz
        "thrust_max": 8.5,   # 单电机最大推力 N，求解器里乘 4 得总推力上限
    }
    for key, value in expect.items():
        got = getattr(dx, key)
        flag = "OK  " if abs(float(got) - value) < 1e-9 else "FAIL"
        print("%s dx.%-12s = %s (expect %s)" % (flag, key, got, value))


def check_policy_import():
    """确认两个策略类能加载。构造参数 distr_identity 是 fork 特有的必填项。"""
    try:
        from training_modules.mlp_mpc_policy import MlpMpcPolicy
        from training_modules.mlp_only_policy import MlpOnlyPolicy
        print("OK   import MlpMpcPolicy / MlpOnlyPolicy")
    except Exception as exc:
        print("FAIL import policy classes: %s: %s" % (type(exc).__name__, exc))


def check_predict_signature():
    """核对 fork 的策略 predict 是否比标准 SB3 多一个 drone_state 参数。

    这个参数加在 BasePolicy.predict 上；PPO.predict 的第二个位置参数 state
    会原样转交给策略，所以外层 PPO.predict 的参数表里看不到 drone_state。
    """
    import inspect

    from stable_baselines3.common.policies import BasePolicy

    params = list(inspect.signature(BasePolicy.predict).parameters)
    print("BasePolicy.predict params:", params)
    if "drone_state" in params:
        print("OK   policy predict needs drone_state; env must provide state()")
    else:
        print("FAIL policy predict has no drone_state; check submodule commit")


if __name__ == "__main__":
    check_imports()
    check_drone()
    check_policy_import()
    check_predict_signature()
    print("done")