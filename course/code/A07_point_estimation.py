"""A07 点估计 —— 矩估计、MLE、MAP、偏差-方差、Fisher 信息与 Cramér–Rao 下界。
运行：python A07_point_estimation.py   （Python 3.13+，numpy、scipy）
市场参数均为示意值，非真实数据。
"""
import numpy as np
from scipy import stats, optimize, special

rng = np.random.default_rng(7)

# ---------- 1. MLE：数值最大化对数似然 vs 闭式解（正态的 μ, σ） ----------
x = rng.normal(0.05, 0.2, 60)                       # 60 个月度收益（示意）
nll = lambda th: -stats.norm.logpdf(x, th[0], np.exp(th[1])).sum()   # 用 log σ 保证 σ > 0
res = optimize.minimize(nll, x0=[0.0, np.log(0.1)])
print(f"[1] 正态 MLE：数值优化 μ̂ = {res.x[0]:.5f}, σ̂ = {np.exp(res.x[1]):.5f}   "
      f"闭式 x̄ = {x.mean():.5f}, √(Σ(x−x̄)²/n) = {x.std(ddof=0):.5f}")

# ---------- 2. σ² 的三种估计：除以 n−1、n、n+1 ----------
n, reps, sig2 = 10, 400_000, 1.0
xs = rng.standard_normal((reps, n))
ss = ((xs - xs.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
print(f"[2] 正态 σ² = 1，n = {n}：")
for c in [n - 1, n, n + 1]:
    est = ss / c
    bias, var = est.mean() - sig2, est.var()
    print(f"    除以 {c:>2}：偏差 {bias:+.4f}（理论 {(n - 1) / c - 1:+.4f}）  方差 {var:.4f}（理论 {2 * (n - 1) / c**2:.4f}）  "
          f"MSE {bias**2 + var:.4f}（理论 {((n - 1) / c - 1) ** 2 + 2 * (n - 1) / c**2:.4f}）")

# ---------- 3. 指数分布 λ 的 MLE：有偏；Fisher 信息与 CR 下界 ----------
lam, n = 2.0, 20
xb = rng.exponential(1 / lam, (reps, n)).mean(axis=1)
mle, unb = 1 / xb, (n - 1) / (n * xb)
print(f"[3] Exp(λ=2), n = {n}：E[1/x̄] = {mle.mean():.4f}（理论 nλ/(n−1) = {n * lam / (n - 1):.4f}）")
print(f"    无偏版 (n−1)/(n x̄)：方差 {unb.var():.5f}（理论 λ²/(n−2) = {lam**2 / (n - 2):.5f}）  CR 下界 λ²/n = {lam**2 / n:.5f}")

# ---------- 4. Gamma 形状参数：矩估计 vs MLE ----------
k_true, th_true, n, reps4 = 2.0, 0.5, 50, 4_000
mom, mle_k = [], []
for _ in range(reps4):
    g = rng.gamma(k_true, th_true, n)
    mom.append(g.mean() ** 2 / g.var(ddof=0))
    s = np.log(g.mean()) - np.log(g).mean()              # MLE：解 ln k − ψ(k) = s
    mle_k.append(optimize.brentq(lambda k: np.log(k) - special.digamma(k) - s, 1e-3, 1e3))
mom, mle_k = np.array(mom), np.array(mle_k)
print(f"[4] Gamma(k=2, θ=0.5), n = {n}：k 的矩估计 均值 {mom.mean():.3f} 方差 {mom.var():.4f}   "
      f"MLE 均值 {mle_k.mean():.3f} 方差 {mle_k.var():.4f}   相对效率 Var(MLE)/Var(MoM) = {mle_k.var() / mom.var():.3f}")

# ---------- 5. 非正则情形：Uniform(0, θ) ----------
th, n = 1.0, 20
u = rng.uniform(0, th, (reps, n))
for name, est, theo in [("矩估计 2x̄", 2 * u.mean(axis=1), th**2 / (3 * n)),
                        ("MLE max", u.max(axis=1), th**2 * n / ((n + 1) ** 2 * (n + 2))),
                        ("无偏 (n+1)/n·max", (n + 1) / n * u.max(axis=1), th**2 / (n * (n + 2)))]:
    print(f"[5] U(0,1), n = {n}：{name:<16} 均值 {est.mean():.4f}  方差 {est.var():.6f}（理论 {theo:.6f}）")

# ---------- 6. MAP：Beta 先验下的胜率估计 ----------
n, a, b = 30, 10.0, 10.0                              # 先验 Beta(10, 10)：均值 0.5，强度 a+b = 20
print(f"[6] 胜率估计，n = {n} 笔交易，先验 Beta({a:.0f},{b:.0f})：MSE 对比")
for p in [0.5, 0.55, 0.6, 0.7]:
    k = rng.binomial(n, p, reps)
    m_mle, m_map = k / n, (k + a - 1) / (n + a + b - 2)
    print(f"    真 p = {p:.2f}：MSE(MLE) = {np.mean((m_mle - p) ** 2):.5f}（理论 {p * (1 - p) / n:.5f}）   MSE(MAP) = {np.mean((m_map - p) ** 2):.5f}")

# ---------- 7. 有效性：均值 vs 中位数（正态与 t_3） ----------
n = 101
for name, gen, var_mean, var_med in [
    ("N(0,1)", lambda: rng.standard_normal((100_000, n)), 1 / n, np.pi / (2 * n)),
    ("t_3", lambda: rng.standard_t(3, (100_000, n)), 3 / n, 1 / (4 * n * stats.t.pdf(0, 3) ** 2)),
]:
    d = gen()
    print(f"[7] {name:<6} n = {n}：Var(均值) = {d.mean(axis=1).var():.5f}（理论 {var_mean:.5f}）  "
          f"Var(中位数) = {np.median(d, axis=1).var():.5f}（渐近 {var_med:.5f}）")

# ---------- 8. Merton：均值与波动率的估计精度如何依赖采样频率 ----------
mu_a, sig_a, years = 0.08, 0.20, 5
print(f"[8] 年化 μ = {mu_a}, σ = {sig_a}，{years} 年数据：不同采样频率下估计量的标准差（模拟 4000 次，5 分钟一行只模拟 400 次）")
for name, per_year in [("月度", 12), ("日度", 252), ("5 分钟", 252 * 78)]:
    N, dt = years * per_year, 1 / per_year
    mus, sigs = [], []
    for _ in range(4_000 if per_year < 1000 else 400):
        r = rng.normal(mu_a * dt, sig_a * np.sqrt(dt), N)
        mus.append(r.mean() / dt); sigs.append(r.std(ddof=1) / np.sqrt(dt))
    print(f"    {name:<5} N = {N:>6}：sd(μ̂) = {np.std(mus):.4f}（理论 σ/√T = {sig_a / np.sqrt(years):.4f}）   "
          f"sd(σ̂) = {np.std(sigs):.5f}（理论 σ/√(2N) = {sig_a / np.sqrt(2 * N):.5f}）")
