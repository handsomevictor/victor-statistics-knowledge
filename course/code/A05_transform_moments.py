"""A05 随机变量变换与矩 —— 变量变换公式、Box–Muller、MGF、特征函数、累积量。
运行：python A05_transform_moments.py   （Python 3.13+，numpy、scipy）
市场参数均为示意值，非真实数据。
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(5)
N = 400_000

# ---------- 1. 变量变换公式：f_Y(y) = f_X(g⁻¹(y)) |d g⁻¹/dy| ----------
x = rng.standard_normal(N)
y_exp = np.exp(x)                                  # 单调：Y = e^X
f_exp = lambda y: stats.norm.pdf(np.log(y)) / y   # g⁻¹(y) = ln y，|d g⁻¹/dy| = 1/y
y_sq = x**2                                        # 非单调：Y = X²，两个分支 ±√y
f_sq = lambda y: (stats.norm.pdf(np.sqrt(y)) + stats.norm.pdf(-np.sqrt(y))) / (2 * np.sqrt(y))

def ks_from_pdf(sample, pdf, lower):
    """把手推密度数值积分成 CDF（scipy.integrate.quad），在样本的 400 个分位点上与经验 CDF 比较。"""
    from scipy.integrate import quad
    s = np.sort(sample)
    idx = np.linspace(0, len(s) - 1, 400).astype(int)
    pts = s[idx]
    F, acc, prev = [], 0.0, lower
    for p_ in pts:                                  # 逐段累加，避免重复积分
        acc += quad(pdf, prev, p_, limit=200)[0]
        F.append(acc); prev = p_
    ecdf = (idx + 1) / len(s)
    return np.max(np.abs(ecdf - np.array(F)))

print("[1] 手推密度 vs 模拟（在 400 个样本分位点上的 KS 距离）与 scipy 对照")
print(f"    Y = e^X ：KS = {ks_from_pdf(y_exp, f_exp, 0.0):.4f}   手推 f_Y(1.5) = {f_exp(1.5):.6f}   scipy lognorm = {stats.lognorm.pdf(1.5, s=1):.6f}")
print(f"    Y = X²  ：KS = {ks_from_pdf(y_sq, f_sq, 0.0):.4f}   手推 f_Y(0.8) = {f_sq(0.8):.6f}   scipy chi2(1) = {stats.chi2.pdf(0.8, 1):.6f}")

# ---------- 2. Box–Muller：两个均匀 → 两个独立标准正态 ----------
u1, u2 = rng.random(N), rng.random(N)
r = np.sqrt(-2 * np.log(1 - u1))                   # 半径：R² = −2 ln U₁ ~ Exp(1/2) = χ²₂
z1, z2 = r * np.cos(2 * np.pi * u2), r * np.sin(2 * np.pi * u2)
print(f"[2] Box–Muller：KS(z1) = {stats.kstest(z1, 'norm').statistic:.4f}  KS(z2) = {stats.kstest(z2, 'norm').statistic:.4f}"
      f"  corr(z1,z2) = {np.corrcoef(z1, z2)[0, 1]:+.4f}  corr(z1²,z2²) = {np.corrcoef(z1**2, z2**2)[0, 1]:+.4f}")

# ---------- 3. 看涨期权收益 = 变换 max(S_T − K, 0)：混合型分布 ----------
S0, K, sig_T = 100.0, 110.0, 0.035 * np.sqrt(30)   # 30 天，日波动 3.5%，零利率零漂移（示意）
mu_T = -sig_T**2 / 2                               # 让 E[S_T] = S0（鞅）
S_T = S0 * np.exp(mu_T + sig_T * rng.standard_normal(N))
payoff = np.maximum(S_T - K, 0)
d1 = (np.log(S0 / K) + sig_T**2 / 2) / sig_T
bs = S0 * stats.norm.cdf(d1) - K * stats.norm.cdf(d1 - sig_T)
print(f"[3] 30 天看涨期权 K={K:.0f}：P(收益=0) = {np.mean(payoff == 0):.4f}（理论 {stats.norm.cdf(-(d1 - sig_T)):.4f}）"
      f"   E[收益] 模拟 = {payoff.mean():.4f}   闭式 = {bs:.4f}   收益(E[S_T]) = {max(S_T.mean() - K, 0):.4f}（Jensen）")

# ---------- 4. MGF 的导数给出矩：Gamma(k=3, θ=2)，M(t) = (1 − θt)^(−k)，t < 1/θ ----------
k, th = 3.0, 2.0
M = lambda t: (1 - th * t) ** (-k)
h = 1e-4
m1 = (M(h) - M(-h)) / (2 * h)
m2 = (M(h) - 2 * M(0) + M(-h)) / h**2
g = rng.gamma(k, th, N)
emp_M = lambda t: np.mean(np.exp(t * g))
print(f"[4] Gamma(3,2)：M'(0) ≈ {m1:.4f}（E[X] = kθ = {k*th:.0f}）  M''(0) ≈ {m2:.4f}（E[X²] = k(k+1)θ² = {k*(k+1)*th**2:.0f}）")
print(f"    经验 MGF：t=0.1 时 {emp_M(0.1):.4f} vs 理论 {M(0.1):.4f}；t=0.3 时 {emp_M(0.3):.2f} vs 理论 {M(0.3):.2f}"
      f"（越靠近 1/θ = 0.5，经验 MGF 越不稳定）")

# ---------- 5. 特征函数：n 个柯西的均值，φ(t) 仍是 e^(−|t|) ----------
t = 1.0
print("[5] 柯西样本均值的经验特征函数 |φ̂(1)|（标准柯西理论值 e^(−1) = 0.3679；正态均值则为 e^(−1/(2n))）")
for n in [1, 10, 100]:
    xbar = rng.standard_cauchy((20_000, n)).mean(axis=1)
    zbar = rng.standard_normal((20_000, n)).mean(axis=1)
    print(f"    n = {n:>3}：柯西 {np.abs(np.mean(np.exp(1j * t * xbar))):.4f}   正态 {np.abs(np.mean(np.exp(1j * t * zbar))):.4f}"
          f"（理论 {np.exp(-1 / (2 * n)):.4f}）")

# ---------- 6. 累积量的可加性：多日收益的偏度 ∝ 1/√h，超额峰度 ∝ 1/h ----------
kk = 4.0                                           # 日收益 = σ (G − k)/√k，G ~ Gamma(k)：偏度 2/√k = 1，超额峰度 6/k = 1.5
daily = 0.035 * (rng.gamma(kk, 1.0, (100_000, 64)) - kk) / np.sqrt(kk)
print("[6] h 日收益（独立同分布日收益之和）的偏度与超额峰度")
for hh in [1, 4, 16, 64]:
    agg = daily[:, :hh].sum(axis=1)
    print(f"    h = {hh:>2}：偏度 {stats.skew(agg):.3f}（理论 {1 / np.sqrt(hh):.3f}）  超额峰度 {stats.kurtosis(agg):.3f}（理论 {1.5 / hh:.3f}）")

# ---------- 7. 样本峰度的不稳定：t_5 的超额峰度理论值是 6 ----------
reps, n = 2_000, 1_000
for name, gen, true in [("N(0,1)", lambda: rng.standard_normal((reps, n)), 0.0),
                        ("t_5", lambda: rng.standard_t(5, (reps, n)), 6.0)]:
    kur = stats.kurtosis(gen(), axis=1)
    q = np.percentile(kur, [5, 50, 95])
    print(f"[7] {name:<7} n = {n}：样本超额峰度 中位数 {q[1]:.2f}，90% 区间 [{q[0]:.2f}, {q[2]:.2f}]（理论 {true:.0f}）")
