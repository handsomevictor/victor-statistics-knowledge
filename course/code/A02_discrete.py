"""A02 离散分布 —— numpy 手写 PMF / 采样，再与 scipy.stats 对照。
运行：python A02_discrete.py   （Python 3.13+，numpy、scipy）
市场参数均为示意值，非真实数据。
"""
from math import comb, lgamma, log, exp

import numpy as np
from scipy import optimize, stats

rng = np.random.default_rng(1)


# ---------- 1. 手写 PMF，与 scipy 对照 ----------
def binom_pmf(k, n, p):
    return comb(n, k) * p**k * (1 - p)**(n - k)

def pois_pmf(k, lam):
    return exp(k * log(lam) - lam - lgamma(k + 1))

def geom_pmf(k, p):                       # 首次成功所需的试验次数 k = 1, 2, …
    return (1 - p)**(k - 1) * p

def nbinom_pmf(k, r, p):                  # 第 r 次成功前的失败次数 k = 0, 1, …
    return exp(lgamma(k + r) - lgamma(r) - lgamma(k + 1) + r * log(p) + k * log(1 - p))

def hypergeom_pmf(k, N, K, n):
    return comb(K, k) * comb(N - K, n - k) / comb(N, n)

checks = [
    ("Binomial(20, 0.3), k=6", binom_pmf(6, 20, 0.3), stats.binom.pmf(6, 20, 0.3)),
    ("Poisson(4), k=7", pois_pmf(7, 4), stats.poisson.pmf(7, 4)),
    ("Geometric(0.2), k=3", geom_pmf(3, 0.2), stats.geom.pmf(3, 0.2)),
    ("NegBin(r=2.5, p=0.4), k=5", nbinom_pmf(5, 2.5, 0.4), stats.nbinom.pmf(5, 2.5, 0.4)),
    ("Hypergeom(N=200, K=12, n=30), k=2", hypergeom_pmf(2, 200, 12, 30), stats.hypergeom.pmf(2, 200, 12, 30)),
]
print("[1] 手写 PMF vs scipy")
for name, mine, ref in checks:
    print(f"    {name:<34} 手写 = {mine:.6f}   scipy = {ref:.6f}")

# ---------- 2. 二项 → 泊松：总变差距离与 Le Cam 上界 λ²/n ----------
lam = 3.0
print("[2] Binomial(n, λ/n) 与 Poisson(λ=3) 的总变差距离")
for n in [10, 100, 1000]:
    k = np.arange(0, 60)
    tv = 0.5 * np.abs(stats.binom.pmf(k, n, lam / n) - stats.poisson.pmf(k, lam)).sum()
    print(f"    n = {n:>4}   TV = {tv:.5f}   Le Cam 上界 λ²/n = {lam**2 / n:.5f}")

# ---------- 3. 几何分布的无记忆性 ----------
p, m = 0.1, 7
x = rng.geometric(p, size=2_000_000)          # numpy 的几何分布也是「试验次数」
cond = x[x > m] - m                            # 已经失败 m 次后，还要再等几次
print(f"[3] P(X>m+3 | X>m) = {np.mean(cond > 3):.4f}   P(X>3) = {np.mean(x > 3):.4f}   理论 (1-p)^3 = {(1-p)**3:.4f}")

# ---------- 4. 负二项 = Gamma–泊松混合：过度离散的成交笔数 ----------
mu, r = 50.0, 4.0                              # 每日某类大单笔数：均值 50，离散参数 r
lam_day = rng.gamma(shape=r, scale=mu / r, size=500_000)   # 每天的强度 λ 本身随机
counts = rng.poisson(lam_day)
print(f"[4] 混合计数  均值 = {counts.mean():.3f}   方差 = {counts.var():.2f}   "
      f"理论 μ + μ²/r = {mu + mu**2 / r:.2f}   （泊松会给出方差 = {mu:.0f}）")

# ---------- 5. 用 MLE 拟合泊松与负二项，比较对数似然 ----------
data = counts[:2000]
lam_hat = data.mean()                          # 泊松 MLE 就是样本均值
ll_pois = stats.poisson.logpmf(data, lam_hat).sum()

def nb_negll(log_r):                           # 负二项：给定 r 时 μ 的 MLE 也是样本均值（剖面似然）
    rr = exp(log_r)
    return -stats.nbinom.logpmf(data, rr, rr / (rr + data.mean())).sum()

res = optimize.minimize_scalar(nb_negll, bounds=(-3, 6), method="bounded")
r_hat = exp(res.x)
r_mom = data.mean()**2 / (data.var(ddof=1) - data.mean())   # 矩估计：Var = μ + μ²/r
print(f"[5] 泊松 λ̂ = {lam_hat:.2f}, logL = {ll_pois:.1f}")
print(f"    负二项 r̂(MLE) = {r_hat:.3f}, r̂(矩估计) = {r_mom:.3f}, logL = {-res.fun:.1f}")

# ---------- 6. 超几何：有限总体修正 ----------
N, K, n = 200, 12, 30
draws = rng.hypergeometric(K, N - K, n, size=1_000_000)
p0 = K / N
print(f"[6] 超几何方差  模拟 = {draws.var():.4f}   公式 n·p(1-p)·(N-n)/(N-1) = {n*p0*(1-p0)*(N-n)/(N-1):.4f}   "
      f"二项（有放回）= {n*p0*(1-p0):.4f}")
print(f"    P(一个都没抽到) 超几何 = {stats.hypergeom.pmf(0, N, K, n):.4f}   二项近似 = {(1-p0)**n:.4f}")
