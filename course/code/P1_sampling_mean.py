"""P1 样本均值的抽样分布 —— 先用 numpy 手写，再与 scipy 对照。
运行：python P1_sampling_mean.py   （Python 3.13+，numpy、scipy）
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(42)

# ---- 1. 手写：模拟 M 次「抽 n 个样本、取均值」 ----
mu, sigma = 0.001, 0.035          # 假设的日收益均值 0.1%、波动 3.5%（示意参数，非真实数据）
n, M = 30, 100_000
samples = rng.normal(mu, sigma, size=(M, n))
xbar = samples.mean(axis=1)        # 每一行是一次「30 天的样本」

print(f"E[x̄]   模拟 = {xbar.mean():.6f}   理论 μ        = {mu:.6f}")
print(f"SD(x̄)  模拟 = {xbar.std(ddof=1):.6f}   理论 σ/√n     = {sigma/np.sqrt(n):.6f}")

# ---- 2. 手写标准误：s/√n，以及 95% 区间 ----
one = samples[0]
se_hat = one.std(ddof=1) / np.sqrt(n)
z = 1.959964
print(f"单个样本: x̄ = {one.mean():.5f}, SE^ = {se_hat:.5f}, "
      f"95% 区间 = [{one.mean()-z*se_hat:.5f}, {one.mean()+z*se_hat:.5f}]")

# ---- 3. 与 scipy 对照 ----
print(f"scipy.stats.sem          = {stats.sem(one):.5f}")      # 默认 ddof=1，应与 SE^ 完全一致
lo, hi = stats.norm.interval(0.95, loc=one.mean(), scale=stats.sem(one))
print(f"scipy.stats.norm.interval = [{lo:.5f}, {hi:.5f}]")

# ---- 4. 非正态总体：指数分布（偏态），σ/√n 依然成立 ----
lam = 2.0                          # Exp(λ)：均值 1/λ，标准差 1/λ
xbar_exp = rng.exponential(1 / lam, size=(M, n)).mean(axis=1)
print(f"指数总体 SD(x̄) 模拟 = {xbar_exp.std(ddof=1):.5f}   理论 (1/λ)/√n = {1/lam/np.sqrt(n):.5f}")
print(f"指数总体 x̄ 的偏度 = {stats.skew(xbar_exp):.3f}   理论 2/√n = {2/np.sqrt(n):.3f}")

# ---- 5. 需要多少天才能把 SE 压到 0.05%？ ----
target = 0.0005
print(f"所需样本量 n = (σ/SE)² = {(sigma/target)**2:.0f} 天 ≈ {(sigma/target)**2/365:.1f} 年")
