"""C06 极值理论与尾部风险：GEV、GPD/POT、Hill、VaR/ES 估计与回测。

只用 numpy / scipy。注意 scipy 的形状参数约定：
  genextreme 的 c = -ξ（ξ>0 的 Fréchet 型对应 c<0）；genpareto 的 c = ξ。
"""
import numpy as np
from scipy import stats, optimize

rng = np.random.default_rng(6)
np.set_printoptions(precision=4, suppress=True)

# ---------------------------------------------------------------
print("[1] 正态与厚尾：同样标准差下的尾部概率")
nu = 3
t_sd = np.sqrt(nu / (nu - 2))           # t3 的标准差
for k in [3, 5, 10]:
    pn = stats.norm.sf(k)
    pt = stats.t.sf(k * t_sd, nu)        # 标准化到方差 1 的 t3
    print(f"    P(X > {k:>2} sd)：正态 {pn:.2e}，t3 {pt:.2e}，比值 {pt / pn:.3g}")
print(f"    t3 的尾部指数 α = ν = {nu}，ξ = 1/α = {1 / nu:.3f}")

# ---------------------------------------------------------------
print("\n[2] 块最大值的极限分布（Fisher–Tippett–Gnedenko）")
B = 4000
for n in [5, 50, 500]:
    # 指数分布：M_n - log n → Gumbel
    me = rng.exponential(size=(B, n)).max(axis=1) - np.log(n)
    ks_e = stats.kstest(me, stats.gumbel_r.cdf).statistic
    # Pareto(α=3)：M_n / n^{1/3} → Fréchet(α=3)
    mp = (rng.pareto(3, size=(B, n)) + 1).max(axis=1) / n ** (1 / 3)
    ks_p = stats.kstest(mp, lambda x: np.exp(-np.maximum(x, 1e-12) ** -3.0)).statistic
    # 均匀分布：n(M_n - 1) → 反向 Weibull（ξ=-1）：P(≤x)=e^{x}, x≤0
    mu_ = n * (rng.uniform(size=(B, n)).max(axis=1) - 1)
    ks_u = stats.kstest(mu_, lambda x: np.exp(np.minimum(x, 0))).statistic
    print(f"    n={n:>3}：KS 距离 指数→Gumbel {ks_e:.3f}，Pareto→Fréchet {ks_p:.3f}，均匀→Weibull {ks_u:.3f}")
print(f"    （B={B} 时 KS 的 95% 临界值约 {1.36 / np.sqrt(B):.3f}）")

# 正态的块最大值收敛很慢：拟合 GEV 的 ξ 随块大小的变化
for n in [20, 250, 2500]:
    mn = rng.standard_normal(size=(2000, n)).max(axis=1)
    c, loc, sc = stats.genextreme.fit(mn)
    print(f"    正态块大小 {n:>4}：拟合 GEV 的 ξ = {-c:+.3f}（极限为 0，收敛极慢）")

# ---------------------------------------------------------------
print("\n[3] 对日损失（t3，日波动 3%）的月度最大值拟合 GEV")
n_days = 21 * 240                      # 20 年，每月 21 个交易日
loss = 3 * rng.standard_t(nu, size=n_days) / t_sd    # 损失 = -收益，单位 %
bm = loss.reshape(-1, 21).max(axis=1)
c, loc, sc = stats.genextreme.fit(bm)
xi = -c
print(f"    {len(bm)} 个月度最大值；GEV MLE：ξ={xi:.3f}，μ={loc:.3f}，σ={sc:.3f}")
for T in [10, 100]:      # T 个月一遇
    z = stats.genextreme.ppf(1 - 1 / T, c, loc, sc)
    tr = stats.t.ppf((1 - 1 / T) ** (1 / 21), nu) * 3 / t_sd
    print(f"    {T:>3} 个月一遇的单日损失：GEV {z:.2f}%，真值 {tr:.2f}%")
# 手算返回水平公式
T = 100; yp = -np.log(1 - 1 / T)
z_hand = loc + sc / xi * (yp ** (-xi) - 1)
print(f"    手算：z_T = μ + σ/ξ·[(−log(1−1/T))^(−ξ) − 1] = {z_hand:.2f}%")
bs = []
for r in range(200):
    sim = stats.genextreme.rvs(c, loc, sc, size=len(bm), random_state=rng)
    cb, lb, sb = stats.genextreme.fit(sim)
    bs.append([stats.genextreme.ppf(0.9, cb, lb, sb), stats.genextreme.ppf(0.99, cb, lb, sb), -cb])
bs = np.array(bs)
print(f"    参数自助法 95% 区间（200 次）：10 个月一遇 [{np.quantile(bs[:, 0], 0.025):.1f}, {np.quantile(bs[:, 0], 0.975):.1f}]，"
      f"100 个月一遇 [{np.quantile(bs[:, 1], 0.025):.1f}, {np.quantile(bs[:, 1], 0.975):.1f}]，ξ [{np.quantile(bs[:, 2], 0.025):.2f}, {np.quantile(bs[:, 2], 0.975):.2f}]")

# ---------------------------------------------------------------
print("\n[4] 超阈值（POT）与 GPD：阈值的选择")
n = 5000
L = 3 * rng.standard_t(nu, size=n) / t_sd
Ls = np.sort(L)
print("    平均超额 e(u) = E[L-u | L>u]，GPD 下关于 u 线性、斜率 ξ/(1-ξ)：")
for q in [0.80, 0.90, 0.95, 0.975, 0.99]:
    u = np.quantile(L, q); ex = L[L > u] - u
    print(f"      u = {q:.3f} 分位 = {u:5.2f}%：超额个数 {len(ex):>4}，平均超额 {ex.mean():.2f}")
print("    不同阈值下 GPD 的 MLE（真值 ξ = 0.333）：")
for q in [0.80, 0.90, 0.95, 0.975, 0.99]:
    u = np.quantile(L, q); ex = L[L > u] - u
    xi_, _, be_ = stats.genpareto.fit(ex, floc=0)
    # 观测信息的近似标准误：Var(ξ̂) ≈ (1+ξ)^2 / N_u
    se = (1 + xi_) / np.sqrt(len(ex))
    print(f"      q={q:.3f}：N_u={len(ex):>4}，ξ̂={xi_:.3f}（±{1.96 * se:.3f}），β̂={be_:.3f}")

# ---------------------------------------------------------------
print("\n[5] Hill 估计量")
Ld = Ls[::-1]                                   # 降序
for k in [25, 50, 100, 250, 500, 1000]:
    h = np.mean(np.log(Ld[:k])) - np.log(Ld[k])
    print(f"    k={k:>4}：Hill ξ̂ = {h:.3f}，α̂ = {1 / h:.2f}")

# ---------------------------------------------------------------
print("\n[6] VaR 与 ES：正态、历史模拟、GPD 与真值")
u = np.quantile(L, 0.95); ex = L[L > u] - u
xi_g, _, be_g = stats.genpareto.fit(ex, floc=0); Nu = len(ex)
def gpd_var(p):
    return u + be_g / xi_g * (((n / Nu) * (1 - p)) ** (-xi_g) - 1)
def gpd_es(p):
    v = gpd_var(p); return v / (1 - xi_g) + (be_g - xi_g * u) / (1 - xi_g)
mu_n, sd_n = L.mean(), L.std(ddof=1)
def t_var(p): return stats.t.ppf(p, nu) * 3 / t_sd
def t_es(p):
    q = stats.t.ppf(p, nu)
    return (stats.t.pdf(q, nu) / (1 - p) * (nu + q ** 2) / (nu - 1)) * 3 / t_sd
print("    p      | 正态 VaR | 历史 VaR | GPD VaR | 真 VaR || 正态 ES | 历史 ES | GPD ES | 真 ES")
for p in [0.99, 0.995, 0.999]:
    nv = mu_n + sd_n * stats.norm.ppf(p); ne = mu_n + sd_n * stats.norm.pdf(stats.norm.ppf(p)) / (1 - p)
    hv = np.quantile(L, p); he = L[L >= hv].mean()
    print(f"    {p:.3f}  | {nv:7.2f} | {hv:7.2f}  | {gpd_var(p):6.2f}  | {t_var(p):6.2f} || {ne:6.2f}  | {he:6.2f}  | {gpd_es(p):6.2f} | {t_es(p):6.2f}")
print(f"    （阈值 u = 95% 分位 = {u:.2f}%，N_u = {Nu}，ξ̂ = {xi_g:.3f}，β̂ = {be_g:.3f}）")

print("\n    手算例：u=4%，N_u/n=0.05，ξ=0.3，β=2 → 99% VaR 与 ES")
u0, r0, x0, b0, p0 = 4.0, 0.05, 0.3, 2.0, 0.99
v0 = u0 + b0 / x0 * ((r0 / (1 - p0)) ** x0 - 1)
e0 = v0 / (1 - x0) + (b0 - x0 * u0) / (1 - x0)
print(f"    VaR = 4 + (2/0.3)·[(0.05/0.01)^0.3 − 1] = {v0:.3f}%；ES = VaR/(1−ξ) + (β−ξu)/(1−ξ) = {e0:.3f}%")

# 抽样不确定性：重复 300 次，比较 99.9% VaR 估计的偏差与离散程度
reps = []
for r in range(300):
    Lr = 3 * rng.standard_t(nu, size=2000) / t_sd
    ur = np.quantile(Lr, 0.95); er = Lr[Lr > ur] - ur
    xr, _, br = stats.genpareto.fit(er, floc=0)
    gv = ur + br / xr * ((2000 / len(er) * 0.001) ** (-xr) - 1)
    reps.append([np.quantile(Lr, 0.999), gv, Lr.mean() + Lr.std() * stats.norm.ppf(0.999)])
reps = np.array(reps)
print(f"\n    n=2000 重复 300 次，99.9% VaR（真值 {t_var(0.999):.2f}）：")
for j, nm in enumerate(["历史模拟", "GPD", "正态"]):
    print(f"      {nm}：均值 {reps[:, j].mean():.2f}，标准差 {reps[:, j].std():.2f}，RMSE {np.sqrt(np.mean((reps[:, j] - t_var(0.999)) ** 2)):.2f}")

# ---------------------------------------------------------------
print("\n[7] 条件 EVT（McNeil–Frey）与 VaR 回测")
def sim_garch(n, w, a, b, nu, rng):
    z = rng.standard_t(nu, size=n) / np.sqrt(nu / (nu - 2))
    s2 = np.empty(n); r = np.empty(n); s2[0] = w / (1 - a - b)
    for t in range(n):
        if t: s2[t] = w + a * r[t - 1] ** 2 + b * s2[t - 1]
        r[t] = np.sqrt(s2[t]) * z[t]
    return r, np.sqrt(s2)
def garch_filter(r, w, a, b):
    s2 = np.empty(len(r)); s2[0] = np.var(r)
    for t in range(1, len(r)): s2[t] = w + a * r[t - 1] ** 2 + b * s2[t - 1]
    return np.sqrt(s2)
def garch_nll(th, r):
    w, a, b = th
    s = garch_filter(r, w, a, b)
    return 0.5 * np.sum(np.log(2 * np.pi * s ** 2) + (r / s) ** 2)

def kupiec(x, n, p):
    pi = x / n
    l0 = (n - x) * np.log(1 - p) + x * np.log(p)
    l1 = (n - x) * np.log(1 - pi) + (x * np.log(pi) if x > 0 else 0)
    lr = -2 * (l0 - l1); return lr, stats.chi2.sf(lr, 1)
def christoffersen(h):
    h = h.astype(int); a, b = h[:-1], h[1:]
    n00 = np.sum((a == 0) & (b == 0)); n01 = np.sum((a == 0) & (b == 1))
    n10 = np.sum((a == 1) & (b == 0)); n11 = np.sum((a == 1) & (b == 1))
    p01 = n01 / (n00 + n01); p11 = n11 / (n10 + n11) if n10 + n11 else 0; p1 = (n01 + n11) / len(a)
    def ll(k, q): return k * np.log(q) if k > 0 else 0.0
    l0 = ll(n00 + n10, 1 - p1) + ll(n01 + n11, p1)
    l1 = ll(n00, 1 - p01) + ll(n01, p01) + ll(n10, 1 - p11) + ll(n11, p11)
    lr = -2 * (l0 - l1); return lr, stats.chi2.sf(lr, 1), n11
# 重新参数化：ω=e^θ0，α+β=logistic(θ1)，α/(α+β)=logistic(θ2)，无约束优化
def unpack(th):
    w = np.exp(th[0]); pers = 1 / (1 + np.exp(-th[1])); fr = 1 / (1 + np.exp(-th[2]))
    return w, pers * fr, pers * (1 - fr)

N, n_tr, W, p = 3500, 1500, 500, 0.99
NAMES = ["正态（滚动 500 天）", "历史模拟（滚动 500 天）", "GARCH-正态", "GARCH-EVT"]
def backtest(rng, verbose=False):
    ret, _ = sim_garch(N, 0.2, 0.10, 0.88, 4, rng); lossg = -ret
    fit = optimize.minimize(lambda th: garch_nll(unpack(th), ret[:n_tr]), [np.log(0.1), 3.0, -2.0], method="BFGS")
    w_h, a_h, b_h = unpack(fit.x)
    sig = garch_filter(ret, w_h, a_h, b_h)       # σ_t 只用到 t-1 的信息
    zres = lossg[:n_tr] / sig[:n_tr]
    uz = np.quantile(zres, 0.90); exz = zres[zres > uz] - uz
    xz, _, bz = stats.genpareto.fit(exz, floc=0)
    qz_evt = uz + bz / xz * ((n_tr / len(exz) * (1 - p)) ** (-xz) - 1)
    win = np.lib.stride_tricks.sliding_window_view(lossg, W)[n_tr - W:N - W]   # 第 t 天之前的 500 天
    test = np.arange(n_tr, N)
    V = [win.mean(1) + win.std(1, ddof=1) * stats.norm.ppf(p), np.quantile(win, p, axis=1),
         sig[test] * stats.norm.ppf(p), sig[test] * qz_evt]
    if verbose:
        print(f"    第一条路径：GARCH(1,1) 拟合（前 {n_tr} 天，正态 QMLE）ω={w_h:.3f}，α={a_h:.3f}，β={b_h:.3f}（真值 0.2, 0.10, 0.88）")
        print(f"    标准化残差的 GPD：ξ̂={xz:.3f}；99% 分位 {qz_evt:.3f}（正态 2.326，真 t4 标准化 {stats.t.ppf(p, 4) / np.sqrt(2):.3f}）")
    return [lossg[test] > v for v in V]

nt = N - n_tr
hits = backtest(rng, verbose=True)
print(f"    回测 {nt} 天，99% VaR，期望突破 {nt * (1 - p):.0f} 次：")
for k, h in zip(NAMES, hits):
    lr, pv = kupiec(h.sum(), nt, 1 - p); lri, pvi, n11 = christoffersen(h)
    print(f"      {k:<16} 突破 {h.sum():>3} 次（{100 * h.mean():.2f}%）；Kupiec p={pv:.3f}；独立性 p={pvi:.3f}（连续突破 {n11} 次）")
R = 40; res = np.zeros((R, 4, 3))
for r in range(R):
    for m, h in enumerate(backtest(rng)):
        res[r, m] = [h.mean(), kupiec(h.sum(), nt, 1 - p)[1] < 0.05, christoffersen(h)[1] < 0.05]
print(f"    重复 {R} 条路径：平均突破率、Kupiec 拒绝率、独立性检验拒绝率（5% 水平）")
for m, k in enumerate(NAMES):
    print(f"      {k:<16} {100 * res[:, m, 0].mean():.2f}%   {100 * res[:, m, 1].mean():3.0f}%   {100 * res[:, m, 2].mean():3.0f}%")

print("\n    手算 Kupiec：n=2000，p=1%，突破 x=32 次")
x, nn, pp = 32, 2000, 0.01
lr = -2 * ((nn - x) * np.log(1 - pp) + x * np.log(pp) - (nn - x) * np.log(1 - x / nn) - x * np.log(x / nn))
print(f"    LR = {lr:.3f}，p 值 = {stats.chi2.sf(lr, 1):.4f}（χ²₁ 的 5% 临界值 3.841）")
