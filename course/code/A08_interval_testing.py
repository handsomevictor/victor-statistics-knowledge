"""A08 区间估计与假设检验 —— 置信区间覆盖率、p 值、功效、z / t / χ² / F 检验及其稳健性。
运行：python A08_interval_testing.py   （Python 3.13+，numpy、scipy）
市场参数均为示意值，非真实数据。
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(8)

# ---------- 1. t 区间的覆盖率：正态 vs 偏态（对数正态） ----------
print("[1] 名义 95% 的 t 区间 x̄ ± t_{n−1,0.975}·s/√n 的实际覆盖率（20000 次）")
mu_ln = np.exp(0.5)                                   # LogN(0,1) 的均值
for n in [10, 30, 100]:
    tq = stats.t.ppf(0.975, n - 1)
    cov = {}
    for name, gen, mu in [("正态", lambda: rng.standard_normal((20_000, n)), 0.0),
                          ("对数正态", lambda: np.exp(rng.standard_normal((20_000, n))), mu_ln)]:
        x = gen()
        m, s = x.mean(axis=1), x.std(axis=1, ddof=1)
        cov[name] = np.mean(np.abs(m - mu) <= tq * s / np.sqrt(n))
    print(f"    n = {n:>3}：正态 {cov['正态']:.4f}   对数正态 {cov['对数正态']:.4f}")

# ---------- 2. 比例的区间：Wald vs Wilson vs Clopper–Pearson（精确覆盖率） ----------
n = 50
k = np.arange(n + 1)
ph = k / n
z = stats.norm.ppf(0.975)
wald = np.c_[ph - z * np.sqrt(ph * (1 - ph) / n), ph + z * np.sqrt(ph * (1 - ph) / n)]
wil = np.array([stats.binomtest(int(kk), n).proportion_ci(0.95, method="wilson") for kk in k])
cp = np.array([stats.binomtest(int(kk), n).proportion_ci(0.95, method="exact") for kk in k])
print(f"[2] 胜率的 95% 区间，n = {n}：精确覆盖率 Σ_k P(k)·1{{p ∈ CI(k)}}")
for p in [0.05, 0.1, 0.3, 0.5]:
    w = stats.binom.pmf(k, n, p)
    c = lambda ci: np.sum(w[(ci[:, 0] <= p) & (p <= ci[:, 1])])
    print(f"    p = {p:.2f}：Wald {c(wald):.4f}   Wilson {c(wil):.4f}   Clopper–Pearson {c(cp):.4f}")

# ---------- 3. 策略收益的 t 检验：t ≈ 年化夏普 × √年数 ----------
T, sr = 3 * 252, 1.0
r = rng.normal(sr / np.sqrt(252) * 0.02, 0.02, T)
res = stats.ttest_1samp(r, 0.0, alternative="greater")
sr_hat = r.mean() / r.std(ddof=1) * np.sqrt(252)
print(f"[3] 3 年日收益，真实 SR = 1：t = {res.statistic:.3f}   SR̂·√3 = {sr_hat * np.sqrt(3):.3f}   单侧 p = {res.pvalue:.4f}")

# ---------- 4. 单样本 t 检验的功效：非中心 t 分布 vs 模拟 ----------
alpha, d = 0.05, 0.3                                   # 效应量 d = (μ − μ0)/σ
print(f"[4] 单侧 t 检验功效，α = {alpha}，效应量 d = {d}")
for n in [20, 50, 100]:
    tc = stats.t.ppf(1 - alpha, n - 1)
    power = stats.nct.sf(tc, n - 1, d * np.sqrt(n))
    x = rng.normal(d, 1, (20_000, n))
    t = x.mean(axis=1) / (x.std(axis=1, ddof=1) / np.sqrt(n))
    approx = stats.norm.sf(stats.norm.ppf(1 - alpha) - d * np.sqrt(n))
    print(f"    n = {n:>3}：非中心 t {power:.4f}   模拟 {np.mean(t > tc):.4f}   正态近似 {approx:.4f}")

# ---------- 5. 要多少年才能以 80% 功效检验出夏普比率 > 0？ ----------
za, zb = stats.norm.ppf(0.95), stats.norm.ppf(0.80)
print("[5] 单侧 α = 5%、功效 80% 所需年数 ((z_{0.95} + z_{0.80}) / SR)²：" +
      "   ".join(f"SR={s}: {((za + zb) / s) ** 2:.1f} 年" for s in [0.5, 1.0, 2.0]))

# ---------- 6. 非正态下检验的实际水平（名义 5%） ----------
reps = 20_000
def size(gen, test):
    return np.mean([test(*gen()) for _ in range(reps)])
n = 20
tt = size(lambda: (np.exp(rng.standard_normal(n)),), lambda x: stats.ttest_1samp(x, np.exp(0.5)).pvalue < 0.05)
n = 50
t5 = lambda: rng.standard_t(5, n) / np.sqrt(5 / 3)    # 单位方差
chi = size(lambda: (t5(),), lambda x: 2 * min(stats.chi2.cdf((n - 1) * x.var(ddof=1), n - 1),
                                                stats.chi2.sf((n - 1) * x.var(ddof=1), n - 1)) < 0.05)
ff = size(lambda: (t5(), t5()), lambda a, b: 2 * min(stats.f.cdf(a.var(ddof=1) / b.var(ddof=1), n - 1, n - 1),
                                                      stats.f.sf(a.var(ddof=1) / b.var(ddof=1), n - 1, n - 1)) < 0.05)
lev = size(lambda: (t5(), t5()), lambda a, b: stats.levene(a, b, center="median").pvalue < 0.05)
print(f"[6] 实际拒绝率：t 检验（对数正态, n=20）{tt:.4f}   χ² 方差检验（t_5, n=50）{chi:.4f}   "
      f"F 检验（t_5, 50 vs 50）{ff:.4f}   Brown–Forsythe（同上）{lev:.4f}")

# ---------- 7. χ² 独立性检验：今天涨跌 vs 明天涨跌 ----------
ret = rng.standard_normal(1000)                       # 独立：不应拒绝
up = ret > 0
tab = np.array([[np.sum(up[:-1] & up[1:]), np.sum(up[:-1] & ~up[1:])],
                [np.sum(~up[:-1] & up[1:]), np.sum(~up[:-1] & ~up[1:])]])
chi2, p, dof, exp = stats.chi2_contingency(tab, correction=False)
by_hand = ((tab - exp) ** 2 / exp).sum()
print(f"[7] 涨跌列联表 {tab.tolist()}：χ² = {chi2:.4f}（手算 {by_hand:.4f}），自由度 {dof}，p = {p:.4f}")

# ---------- 8. 零假设下 p 值服从 U(0,1) ----------
x = rng.standard_normal((10_000, 30))
pv = stats.ttest_1samp(x, 0.0, axis=1).pvalue
print(f"[8] 10000 个零假设下的 t 检验 p 值：P(p<0.05) = {np.mean(pv < 0.05):.4f}   "
      f"P(p<0.01) = {np.mean(pv < 0.01):.4f}   与 U(0,1) 的 KS 检验 p = {stats.kstest(pv, 'uniform').pvalue:.3f}")
