"""A06 极限定理 —— 大数定律、集中不等式、CLT、Delta 方法、夏普比率的标准误、厚尾与相关性。
运行：python A06_limit_theorems.py   （Python 3.13+，numpy、scipy）
市场参数均为示意值，非真实数据。
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(6)

# ---------- 1. 大数定律：n = 10⁵ 时的样本均值 ----------
n = 100_000
gens = {
    "正态 N(0,1)": (lambda: rng.standard_normal(n), 0.0),
    "指数 Exp(1)": (lambda: rng.exponential(1.0, n), 1.0),
    "t_3": (lambda: rng.standard_t(3, n), 0.0),
    "帕累托 α=1.5": (lambda: (1 - rng.random(n)) ** (-1 / 1.5), 3.0),   # 均值 α/(α−1) = 3，方差无穷
    "柯西": (lambda: rng.standard_cauchy(n), np.nan),
}
print("[1] n = 100,000 时的样本均值（5 次独立重复）")
for name, (g, mu) in gens.items():
    vals = [g().mean() for _ in range(5)]
    print(f"    {name:<10} 真值 {mu:>5}   " + "  ".join(f"{v:8.4f}" for v in vals))

# ---------- 2. 集中不等式：胜率估计 P(|p̂ − p| ≥ ε) ----------
p, eps = 0.55, 0.05
print(f"[2] P(|p̂ − {p}| ≥ {eps})：精确（二项）vs 切比雪夫 p(1−p)/(nε²) vs Hoeffding 2exp(−2nε²)")
for n in [50, 200, 1000]:
    lo, hi = np.ceil(n * (p - eps)) - 1, np.floor(n * (p + eps))      # |k/n − p| < ε ⇔ lo < k ≤ hi（再处理边界）
    k = np.arange(n + 1)
    exact = stats.binom.pmf(k, n, p)[np.abs(k / n - p) >= eps - 1e-12].sum()
    cheb = min(1, p * (1 - p) / (n * eps**2))
    hoef = min(1, 2 * np.exp(-2 * n * eps**2))
    print(f"    n = {n:>4}：精确 {exact:.4f}   切比雪夫 {cheb:.4f}   Hoeffding {hoef:.4f}")

# ---------- 3. CLT：指数分布样本均值标准化后的 KS 距离与偏度 ----------
print("[3] Exp(1) 的标准化样本均值 √n(X̄−1) 与 N(0,1)：精确分布为 Gamma(n, 1/n)")
for n in [5, 30, 200]:
    z = np.linspace(-6, 6, 24_001)
    ks = np.max(np.abs(stats.gamma.cdf(1 + z / np.sqrt(n), n, scale=1 / n) - stats.norm.cdf(z)))
    print(f"    n = {n:>3}：sup|F − Φ| = {ks:.4f}   偏度 2/√n = {2 / np.sqrt(n):.3f}   "
          f"P(Z > 1.645) 精确 {stats.gamma.sf(1 + 1.645 / np.sqrt(n), n, scale=1 / n):.4f}（正态 0.0500）")

# ---------- 4. Delta 方法：log(X̄)，X ~ Exp(1)，n = 50 ----------
n, reps = 50, 200_000
xbar = rng.exponential(1.0, (reps, n)).mean(axis=1)
print(f"[4] Delta 方法：sd(log X̄) 模拟 = {np.log(xbar).std():.4f}   Delta 近似 |g'(μ)|σ/√n = 1/√50 = {1 / np.sqrt(n):.4f}")
print(f"    sd(1/X̄) 模拟 = {(1 / xbar).std():.4f}   Delta 近似 = {1 / np.sqrt(n):.4f}   "
      f"E[1/X̄] 模拟 = {(1 / xbar).mean():.4f}（g(μ) = 1；精确 n/(n−1) = {n / (n - 1):.4f}）")

# ---------- 5. 夏普比率的标准误：3 年日数据 ----------
T, sr_ann, reps = 3 * 252, 1.0, 20_000
mu_d, sd_d = sr_ann / np.sqrt(252) * 0.02, 0.02
for name, draw, g1, g2 in [
    ("正态", lambda: rng.normal(mu_d, sd_d, (reps, T)), 0.0, 0.0),
    ("t_5（方差缩放到同一 σ）", lambda: mu_d + sd_d * rng.standard_t(5, (reps, T)) / np.sqrt(5 / 3), 0.0, 6.0),
]:
    r = draw()
    sr_hat = r.mean(axis=1) / r.std(axis=1, ddof=1) * np.sqrt(252)
    sr_d = sr_ann / np.sqrt(252)
    lo = np.sqrt((1 + sr_d**2 / 2) / T) * np.sqrt(252)                         # Lo (2002)，正态假设
    mertens = np.sqrt((1 + sr_d**2 / 2 - g1 * sr_d + g2 / 4 * sr_d**2) / T) * np.sqrt(252)   # Mertens (2002)
    print(f"[5] {name:<16}：年化 SR̂ 均值 {sr_hat.mean():.3f}，标准差 {sr_hat.std():.3f}   Lo 公式 {lo:.3f}   Mertens 公式 {mertens:.3f}"
          f"   P(SR̂ < 0) = {np.mean(sr_hat < 0):.3f}")

# ---------- 6. 厚尾：帕累托 α=1.5 时 √n(X̄ − μ) 的离散程度随 n 增大 ----------
alpha, mu = 1.5, 3.0
print(f"[6] 帕累托 α = {alpha}：√n(X̄ − μ) 的四分位距（有限方差时应趋于常数；此处按 n^(1/α − 1/2) = n^{1/alpha - 0.5:.3f} 增长）")
for n in [10, 100, 1000, 10_000]:
    m = ((1 - rng.random((4_000, n))) ** (-1 / alpha)).mean(axis=1)
    zz = np.sqrt(n) * (m - mu)
    q75, q25 = np.percentile(zz, [75, 25])
    print(f"    n = {n:>6}：IQR = {q75 - q25:.3f}   中位数 = {np.median(zz):+.3f}")

# ---------- 7. 相关性：AR(1) 收益的样本均值 ----------
rho, n, reps = 0.3, 500, 20_000
e = rng.standard_normal((reps, n))
x = np.empty_like(e); x[:, 0] = e[:, 0] / np.sqrt(1 - rho**2)
for t in range(1, n):
    x[:, t] = rho * x[:, t - 1] + e[:, t]
sd_x = 1 / np.sqrt(1 - rho**2)
print(f"[7] AR(1) ρ = {rho}：sd(X̄) 模拟 {x.mean(axis=1).std():.4f}   朴素 σ/√n = {sd_x / np.sqrt(n):.4f}   "
      f"长期方差公式 σ√((1+ρ)/(1−ρ))/√n = {sd_x * np.sqrt((1 + rho) / (1 - rho)) / np.sqrt(n):.4f}")
