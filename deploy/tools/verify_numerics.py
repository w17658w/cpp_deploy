#!/usr/bin/env python3
"""比较 PyTorch 策略和导出权重的动作，最大绝对误差须小于 1e-5。

    python verify_numerics.py <权重.pth> <导出.bin> [--cpp <test_policy 路径>]

默认用 NumPy 读取二进制，兼容 34/36/38 维。指定 --cpp 时另测真实 38 维 C++ 前向。
"""
import argparse
import io
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HIDDEN, ACT = 256, 12
TOL = 1e-5


def make_observations(dim):
    """前四行只改变目标方向，其余行覆盖不同姿态、触地状态和偏航角边界。"""
    rng = np.random.default_rng(42)
    obs = np.zeros((16, dim), dtype=np.float32)
    obs[:4, :12] = -0.4  # 上一命令 30 mm
    obs[:4, 18:21] = 1
    obs[:4, 32] = 1
    moving = obs[4:]
    moving[:, :12] = rng.uniform(-0.8, 0.8, (12, 12))
    moving[:, 12:15] = rng.uniform(-0.5, 0.5, (12, 3))
    moving[:2, 14] = [np.pi - 0.01, -np.pi + 0.01]
    moving[:, 15:18] = rng.uniform(-2, 2, (12, 3))
    moving[:, 18:30] = rng.integers(0, 2, (12, 12))
    moving[:, 30:33] = rng.uniform(-2, 2, (12, 3))
    if dim == 34:
        moving[:, 33] = rng.uniform(0, 1, 12)
    else:
        moving[:, 33:36] = rng.uniform(-0.3, 0.3, (12, 3))
    if dim == 38:
        theta = np.arange(len(obs)) * (np.pi / 2) - obs[:, 14]
        obs[:, 36:38] = np.column_stack((np.cos(theta), np.sin(theta)))
    return obs


def load_policy(path):
    try:
        data = torch.load(path, map_location='cpu', weights_only=True)
    except pickle.UnpicklingError as exc:
        raise ValueError('无法以 weights_only=True 读取权重。旧版 checkpoint 含 NumPy 对象，'
                         '请改用对应的 vec_weights_best_ep*.pth 或纯策略 state_dict。') from exc
    if not isinstance(data, dict) or not isinstance(data.get('policy', data), dict):
        raise ValueError('需要 policy.state_dict() 或含 policy 字段的 checkpoint')
    state = data.get('policy', data)
    state = {k.removeprefix('policy.'): v for k, v in state.items()}
    if state['net.0.weight'].ndim != 2:
        raise ValueError('net.0.weight 应为二维矩阵')
    dim = state['net.0.weight'].shape[1]
    if dim not in (34, 36, 38):
        raise ValueError(f'不支持的状态维度 {dim}')
    layers = []
    for i, out_dim, in_dim in [(0, HIDDEN, dim), (2, HIDDEN, HIDDEN), (4, 2 * ACT, HIDDEN)]:
        w, b = state[f'net.{i}.weight'], state[f'net.{i}.bias']
        if w.shape != (out_dim, in_dim) or b.shape != (out_dim,):
            raise ValueError(f'net.{i} 形状异常 {w.shape}, {b.shape}')
        layers.append((w.float(), b.float()))
    return dim, layers


@torch.no_grad()
def torch_forward(layers, obs):
    x = torch.from_numpy(obs)
    for w, b in layers[:-1]:
        x = F.relu(F.linear(x, w, b))
    mean = F.linear(x, *layers[-1])[:, :ACT]
    return (torch.tanh(mean) * 0.04 + 0.05).numpy()


def numpy_forward(path, obs):
    sizes = [HIDDEN * obs.shape[1], HIDDEN, HIDDEN * HIDDEN, HIDDEN,
             2 * ACT * HIDDEN, 2 * ACT, ACT, ACT]
    expected = sum(sizes) * 4
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(f'{obs.shape[1]} 维策略需要 {expected} 字节，实际 {actual} 字节')
    data = np.fromfile(path, dtype='<f4')
    if not np.isfinite(data).all():
        raise ValueError('导出权重含 NaN 或 Inf')
    w1, b1, w2, b2, w3, b3, scale, bias = np.split(data, np.cumsum(sizes)[:-1])
    x = np.maximum(0, obs @ w1.reshape(HIDDEN, -1).T + b1)
    x = np.maximum(0, x @ w2.reshape(HIDDEN, -1).T + b2)
    out = x @ w3.reshape(2 * ACT, -1).T + b3
    return np.tanh(out[:, :ACT]) * scale + bias


def cpp_forward(exe, path, obs):
    if obs.shape[1] != 38:
        raise ValueError('test_policy 仅支持 38 维策略')
    stdin = io.StringIO()
    np.savetxt(stdin, obs, fmt='%.9g')
    run = subprocess.run([exe, '--forward', path], input=stdin.getvalue(),
                         stdout=subprocess.PIPE, text=True, check=True, timeout=30)
    return np.loadtxt(io.StringIO(run.stdout), dtype=np.float32, ndmin=2)


def compare(name, ref, actual):
    if actual.shape != ref.shape:
        raise ValueError(f'{name} 输出形状应为 {ref.shape}，实际 {actual.shape}')
    diff = np.abs(ref - actual)
    row, leg = np.unravel_index(diff.argmax(), diff.shape)
    worst = diff[row, leg]
    msg = f'{name} 最大绝对误差 {worst:.3e}（样本 {row + 1}，腿 {leg + 1}）'
    if not np.isfinite(worst) or worst >= TOL:
        raise ValueError(msg)
    print(f'[PASS] {msg}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pth', type=Path)
    parser.add_argument('bin', type=Path)
    parser.add_argument('--cpp', help='test_policy 可执行文件路径')
    args = parser.parse_args()
    dim, layers = load_policy(args.pth)
    obs = make_observations(dim)
    print(f'[check] 输入 {dim} 维，共 {len(obs)} 个样本')
    ref = torch_forward(layers, obs)
    compare('NumPy', ref, numpy_forward(args.bin, obs))
    if args.cpp:
        compare('C++', ref, cpp_forward(args.cpp, args.bin, obs))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, EOFError,
            subprocess.SubprocessError) as exc:
        print(f'[FAIL] {exc}', file=sys.stderr)
        sys.exit(1)
