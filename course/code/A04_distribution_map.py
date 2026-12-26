"""A04 分布关系图谱 —— 用模拟逐条检验分布之间的变换、极限与共轭关系。
运行：python A04_distribution_map.py   （Python 3.13+，numpy、scipy）
市场参数均为示意值，非真实数据。
"""
import numpy as np
from scipy import integrate, stats

rng = np.random.default_rng(4)
N = 200_000


def tv_discrete(samples, pmf, kmax):
    """经验 PMF 与理论 PMF 的总变差距离（离散分布用它代替 KS）。"""
    k = np.arange(kmax + 1)
    emp = np.bincount(np.clip(samples, 0, kmax), minlength=kmax + 1)[: kmax + 1] / len(samples)
    return 0.5 * np.abs(emp - pmf(k)).sum()


# ---------- 1. 变换关系：按「定义」构造，再与目标分布比较 ----------
U = rng.random((N, 5))
Z = rng.standard_normal((N, 4))           # 各行用不同的列，保证各项检验相互独立
E = -np.log1p(-U)                                   # 逆变换：−ln(1−U) ~ Exp(1)
G1, G2 = rng.gamma(2.0, size=N), rng.gamma(5.0, size=N)
lam = np.array([0.5, 1.0, 2.5])                     # 三个独立违约时间的强度
T = rng.exponential(1 / lam, size=(N, 3))

continuous = [
    ("−ln(1−U)             → Exp(1)", E[:, 0], stats.expon()),
    ("Exp(1)+…+Exp(1)（4个）→ Gamma(4, 1)", E[:, :4].sum(1), stats.gamma(4)),
    ("Z²                    → χ²₁", Z[:, 0] ** 2, stats.chi2(1)),
    ("exp(0.3 + 0.5 Z)      → LogN(0.3, 0.5²)", np.exp(0.3 + 0.5 * Z[:, 1]), stats.lognorm(s=0.5, scale=np.exp(0.3))),
    ("Z₁ / Z₂               → Cauchy(0, 1)", Z[:, 2] / Z[:, 3], stats.cauchy()),
    ("G₁/(G₁+G₂)            → Beta(2, 5)", G1 / (G1 + G2), stats.beta(2, 5)),
    ("min(T₁,T₂,T₃)         → Exp(Σλ = 4)", T.min(1), stats.expon(scale=1 / lam.sum())),
    ("U 的第 2 小（n=5）    → Beta(2, 4)", np.sort(U, axis=1)[:, 1], stats.beta(2, 4)),
]
pvals = []
print(f"[1] 连续变换：KS 统计量（N = {N:,}，1% 临界值 1.63/√N = {1.63 / np.sqrt(N):.4f}）")
for name, x, dist in continuous:
    res = stats.ks_1samp(x, dist.cdf)
    pvals.append(res.pvalue)
    print(f"    {name:<38} KS = {res.statistic:.4f}   p = {res.pvalue:.3f}")
print(f"    p < 0.05 的有 {sum(p < 0.05 for p in pvals)} 项（关系全部成立时，8 项中平均应有 0.4 项：p 值在零假设下服从 U(0,1)，见 A08）")

B = rng.random((N, 20)) < 0.3
P = rng.poisson([1.5, 2.0, 0.5], size=(N, 3))
Gm = rng.geometric(0.4, size=(N, 3)) - 1            # 失败次数版本：k = 0, 1, 2, …
discrete = [
    ("20 个 Bernoulli(0.3) 之和 → Bin(20, 0.3)", B.sum(1), lambda k: stats.binom.pmf(k, 20, 0.3), 20),
    ("Pois(1.5)+Pois(2)+Pois(0.5) → Pois(4)", P.sum(1), lambda k: stats.poisson.pmf(k, 4.0), 40),
    ("3 个 Geom(0.4)（失败数）之和 → NB(3, 0.4)", Gm.sum(1), lambda k: stats.nbinom.pmf(k, 3, 0.4), 60),
]
print("    离散变换：总变差距离（抽样误差量级 ≈ 0.002–0.005）")
for name, x, pmf, kmax in discrete:
    print(f"    {name:<38} TV = {tv_discrete(x, pmf, kmax):.4f}")

# ---------- 2. 极限关系：标准化后与 N(0,1) 的 sup|F − Φ| ----------
grid = np.linspace(-8, 8, 20_001)
def sup_dist(cdf, mean, sd):
    return np.max(np.abs(cdf(mean + sd * grid) - stats.norm.cdf(grid)))

print("[2] 极限：标准化分布与 N(0,1) 的最大 CDF 距离")
print("    参数        Gamma(k,1)   t_ν        Poisson(λ)（连续性修正）")
for m in [1, 10, 100, 1000]:
    d_gamma = sup_dist(stats.gamma(m).cdf, m, np.sqrt(m))
    d_t = np.max(np.abs(stats.t.cdf(grid, m) - stats.norm.cdf(grid)))
    k = np.arange(0, int(m + 12 * np.sqrt(m) + 20))
    d_pois = np.max(np.abs(stats.poisson.cdf(k, m) - stats.norm.cdf((k + 0.5 - m) / np.sqrt(m))))
    print(f"    {m:>5}      {d_gamma:.5f}     {d_t:.6f}   {d_pois:.5f}")
print("    → Gamma、Poisson 的距离按 1/√k 下降（偏度 ∝ 1/√k）；对称的 t 按 1/ν 下降（无偏度，只有峰度 ∝ 1/ν）")

# ---------- 3. 共轭：Gamma–Poisson（每日大额爆仓笔数）----------
a0, b0 = 2.0, 0.2                                  # 先验 Gamma(形状 a0, 速率 b0)：均值 10 笔 / 天
x = rng.poisson(14.0, size=12)                     # 12 天的观测（真实强度 14）
a1, b1 = a0 + x.sum(), b0 + len(x)
lam_grid = np.linspace(1e-6, 60, 200_001)
unnorm = stats.gamma.pdf(lam_grid, a0, scale=1 / b0) * np.exp(
    np.sum(stats.poisson.logpmf(x[:, None], lam_grid[None, :]), axis=0))
Z_ = integrate.trapezoid(unnorm, lam_grid)
post_mean_grid = integrate.trapezoid(lam_grid * unnorm, lam_grid) / Z_
post_var_grid = integrate.trapezoid(lam_grid**2 * unnorm, lam_grid) / Z_ - post_mean_grid**2
print(f"[3] Gamma–Poisson：数据 Σx = {x.sum()}, n = {len(x)}")
print(f"    共轭公式 Gamma({a1:.0f}, {b1:.1f})：均值 {a1 / b1:.4f}  方差 {a1 / b1**2:.4f}")
print(f"    网格数值后验           ：均值 {post_mean_grid:.4f}  方差 {post_var_grid:.4f}")

# Normal–Normal：已知日波动 σ，估计漂移 μ
sigma, m0, s0 = 3.5, 0.0, 0.2                      # 先验 μ ~ N(0, 0.2²)（单位 %）
r = rng.normal(0.1, sigma, size=250)
prec = 1 / s0**2 + len(r) / sigma**2
m1 = (m0 / s0**2 + r.sum() / sigma**2) / prec
print(f"    Normal–Normal：样本均值 {r.mean():.4f}% → 后验均值 {m1:.4f}%，后验标准差 {prec**-0.5:.4f}%"
      f"（收缩系数 {(len(r) / sigma**2) / prec:.3f}）")

# ---------- 4. 混合产生新分布 ----------
# (a) Poisson(λ)，λ ~ Gamma(r, θ)  ⇒  NB(r, p = 1/(1+θ))
r_, th = 3.0, 4.0
k = 7
mix_pmf = integrate.quad(lambda l: stats.poisson.pmf(k, l) * stats.gamma.pdf(l, r_, scale=th), 0, np.inf)[0]
print(f"[4] ∫ Pois(7|λ) Gamma(λ|3, θ=4) dλ = {mix_pmf:.6f}   NB(3, 1/5).pmf(7) = {stats.nbinom.pmf(k, r_, 1 / (1 + th)):.6f}")
# (b) N(0, 1/τ)，τ ~ Gamma(ν/2, rate ν/2)  ⇒  t_ν
nu, xv = 4.0, 1.7
mix_pdf = integrate.quad(lambda t: stats.norm.pdf(xv, scale=1 / np.sqrt(t)) * stats.gamma.pdf(t, nu / 2, scale=2 / nu), 0, np.inf)[0]
print(f"    ∫ N(1.7|0,1/τ) Gamma(τ|2, rate 2) dτ = {mix_pdf:.6f}   t_4.pdf(1.7) = {stats.t.pdf(xv, nu):.6f}")
# (c) Bin(n, p)，p ~ Beta(a, b)  ⇒  Beta-Binomial
n, a, b, k = 20, 2.0, 6.0, 5
mix_bb = integrate.quad(lambda p: stats.binom.pmf(k, n, p) * stats.beta.pdf(p, a, b), 0, 1)[0]
print(f"    ∫ Bin(5|20,p) Beta(p|2,6) dp = {mix_bb:.6f}   betabinom(20,2,6).pmf(5) = {stats.betabinom.pmf(k, n, a, b):.6f}")

# ---------- 5. 后验预测：明天的笔数 ~ NB(a1, b1/(b1+1)) ----------
lam_post = rng.gamma(a1, 1 / b1, size=N)
tomorrow = rng.poisson(lam_post)
pred = stats.nbinom(a1, b1 / (b1 + 1))
print(f"[5] 后验预测：模拟均值 {tomorrow.mean():.3f} 方差 {tomorrow.var():.3f}   "
      f"NB 理论 均值 {pred.mean():.3f} 方差 {pred.var():.3f}   TV = {tv_discrete(tomorrow, pred.pmf, 80):.4f}")
print(f"    90% 预测区间 [{pred.ppf(0.05):.0f}, {pred.ppf(0.95):.0f}]；若把 λ 固定为后验均值（泊松），"
      f"区间为 [{stats.poisson.ppf(0.05, a1 / b1):.0f}, {stats.poisson.ppf(0.95, a1 / b1):.0f}]")
