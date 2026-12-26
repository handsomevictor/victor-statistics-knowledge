"""A10 重抽样方法 —— Bootstrap（标准误、置信区间、块 Bootstrap）、置换检验、Jackknife。
运行：python A10_resampling.py   （Python 3.13+，numpy、scipy）
市场参数均为示意值，非真实数据。
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(10)

# ---------- 1. Bootstrap 夏普比率的标准误 vs Lo 公式 ----------
T = 3 * 252
r = 0.0006 + 0.012 * rng.standard_t(4, T) / np.sqrt(2)          # 厚尾日收益（t_4，方差缩放到 0.012²）；真实年化 SR ≈ 0.79
sr = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(252)
B = 5000
boot = np.array([sr(r[rng.integers(0, T, T)]) for _ in range(B)])
lo_se = np.sqrt((1 + (sr(r) / np.sqrt(252)) ** 2 / 2) / T) * np.sqrt(252)
print(f"[1] 3 年日收益：SR̂ = {sr(r):.3f}   Bootstrap SE = {boot.std(ddof=1):.3f}   Lo 公式 SE = {lo_se:.3f}   "
      f"百分位 95% 区间 [{np.percentile(boot, 2.5):.2f}, {np.percentile(boot, 97.5):.2f}]")

# ---------- 2. 一个 Bootstrap 样本包含多少个不同的原始观测？ ----------
n = 100
uniq = np.mean([len(np.unique(rng.integers(0, n, n))) / n for _ in range(20_000)])
print(f"[2] n = {n}：Bootstrap 样本中不同观测的比例 {uniq:.4f}   理论 1 − (1 − 1/n)^n = {1 - (1 - 1 / n) ** n:.4f}（n→∞：1 − 1/e = {1 - np.exp(-1):.4f}）")

# ---------- 3. 区间的覆盖率：对数正态均值，n = 20 ----------
n, reps, B = 20, 1000, 999
mu = np.exp(0.5)
hit = {"正态近似 x̄±1.96·SE*": 0, "百分位": 0, "Bootstrap-t": 0, "BCa (scipy)": 0, "t 区间": 0}
for _ in range(reps):
    x = np.exp(rng.standard_normal(n))
    idx = rng.integers(0, n, (B, n))
    xb = x[idx]
    m_b = xb.mean(axis=1)
    se_b = xb.std(axis=1, ddof=1) / np.sqrt(n)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
    se_boot = m_b.std(ddof=1)
    tstar = (m_b - m) / se_b
    q_lo, q_hi = np.percentile(tstar, [2.5, 97.5])
    cis = {
        "正态近似 x̄±1.96·SE*": (m - 1.96 * se_boot, m + 1.96 * se_boot),
        "百分位": tuple(np.percentile(m_b, [2.5, 97.5])),
        "Bootstrap-t": (m - q_hi * se, m - q_lo * se),
        "t 区间": (m - stats.t.ppf(0.975, n - 1) * se, m + stats.t.ppf(0.975, n - 1) * se),
    }
    bca = stats.bootstrap((x,), np.mean, n_resamples=B, method="BCa", random_state=rng).confidence_interval
    cis["BCa (scipy)"] = (bca.low, bca.high)
    for k, (a, b) in cis.items():
        hit[k] += a <= mu <= b
print(f"[3] 对数正态均值，n = {n}，名义 95%，{reps} 次：" + "   ".join(f"{k} {v / reps:.3f}" for k, v in hit.items()))

# ---------- 4. Bootstrap 失效：样本最大值 ----------
n = 50
x = rng.uniform(0, 1, n)
mx = np.array([x[rng.integers(0, n, n)].max() for _ in range(20_000)])
print(f"[4] U(0,1) 的最大值，n = {n}：P(max* = max) = {np.mean(mx == x.max()):.4f}（理论 1 − (1 − 1/n)^n = {1 - (1 - 1 / n) ** n:.4f}）"
      f"——真实抽样分布是连续的，P(max = 某个值) = 0")

# ---------- 5. 相关数据：独立 Bootstrap vs 块 Bootstrap（AR(1), ρ = 0.5） ----------
rho, n = 0.5, 500
true_sd = np.sqrt((1 + rho) / (1 - rho)) / np.sqrt(1 - rho**2) / np.sqrt(n)   # 长期方差（A06）
def ar1(n):
    e = rng.standard_normal(n); x = np.empty(n); x[0] = e[0] / np.sqrt(1 - rho**2)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + e[t]
    return x
def block_boot_se(x, L, B=1000):
    n = len(x); k = int(np.ceil(n / L))
    starts = rng.integers(0, n - L + 1, (B, k))
    idx = (starts[:, :, None] + np.arange(L)).reshape(B, -1)[:, :n]
    return x[idx].mean(axis=1).std(ddof=1)
res = {L: [] for L in [1, 5, 20, 50]}
for _ in range(200):
    x = ar1(n)
    for L in res:
        res[L].append(block_boot_se(x, L))
print(f"[5] AR(1) ρ = {rho}，n = {n}：真实 sd(x̄) = {true_sd:.4f}；块 Bootstrap SE 的平均：" +
      "   ".join(f"L={L}: {np.mean(v):.4f}" for L, v in res.items()))

# ---------- 6. 置换检验：信号日 vs 非信号日的平均收益 ----------
n = 250
signal = rng.random(n) < 0.3
ret = 0.01 * rng.standard_t(3, n) + 0.005 * signal                  # 信号日平均高 50bp（示意）
obs = ret[signal].mean() - ret[~signal].mean()
perm = np.array([(lambda s: ret[s].mean() - ret[~s].mean())(rng.permutation(signal)) for _ in range(20_000)])
p_perm = (1 + np.sum(np.abs(perm) >= abs(obs))) / (1 + len(perm))
p_welch = stats.ttest_ind(ret[signal], ret[~signal], equal_var=False).pvalue
print(f"[6] 信号日 {signal.sum()} 天：均值差 {obs * 1e4:.1f} bp   置换检验 p = {p_perm:.4f}   Welch t 检验 p = {p_welch:.4f}")

# ---------- 7. Jackknife：偏差校正与标准误 ----------
n = 30
x = rng.standard_normal(n)
plug = lambda v: np.mean((v - v.mean()) ** 2)                     # 方差的 plug-in 估计（除以 n）
loo = np.array([plug(np.delete(x, i)) for i in range(n)])
bias_jk = (n - 1) * (loo.mean() - plug(x))
print(f"[7] 方差 plug-in = {plug(x):.5f}   Jackknife 偏差校正后 = {plug(x) - bias_jk:.5f}   无偏 s² = {x.var(ddof=1):.5f}（二者完全相等）")
y = 0.6 * x + 0.8 * rng.standard_normal(n)
corr = lambda a, b: np.corrcoef(a, b)[0, 1]
loo_c = np.array([corr(np.delete(x, i), np.delete(y, i)) for i in range(n)])
se_jk = np.sqrt((n - 1) / n * np.sum((loo_c - loo_c.mean()) ** 2))
bc = np.array([(lambda i: corr(x[i], y[i]))(rng.integers(0, n, n)) for _ in range(5000)])
r_ = corr(x, y)
print(f"    相关系数 r = {r_:.4f}：Jackknife SE = {se_jk:.4f}   Bootstrap SE = {bc.std(ddof=1):.4f}   正态理论近似 (1 − r²)/√n = {(1 - r_**2) / np.sqrt(n):.4f}")

# ---------- 8. Jackknife 对中位数失效 ----------
n, reps = 99, 2000
true_med_sd, jk = [], []
for _ in range(reps):
    x = rng.standard_normal(n)
    true_med_sd.append(np.median(x))
    loo = np.array([np.median(np.delete(x, i)) for i in range(n)])
    jk.append(np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2)))
print(f"[8] 中位数，n = {n}：真实 sd = {np.std(true_med_sd):.4f}（渐近 √(π/2n) = {np.sqrt(np.pi / (2 * n)):.4f}）   "
      f"Jackknife SE 的中位数 {np.median(jk):.4f}、变异系数 {np.std(jk) / np.mean(jk):.2f}（不稳定且不相合）")
