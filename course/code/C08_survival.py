"""C08 生存分析：删失偏差、Kaplan–Meier 与 Greenwood、Nelson–Aalen、对数秩检验、Cox 比例风险（手写 Newton–Raphson）、
比例风险检验、Weibull 参数模型、一致性指数。

只用 numpy / scipy。场景：交易所上新的代币从上线到「死亡」（日成交额连续低于阈值）的时间，单位：月。
"""
import numpy as np
from scipy import stats, optimize

rng = np.random.default_rng(8)
np.set_printoptions(precision=4, suppress=True)

def km(t, d):
    """Kaplan–Meier：返回事件时间、风险集大小、事件数、S(t)、Greenwood 方差。"""
    t = np.asarray(t, float); d = np.asarray(d, int)
    ut = np.unique(t[d == 1]); S = 1.0; gw = 0.0; out = []
    for u in ut:
        n = np.sum(t >= u); e = np.sum((t == u) & (d == 1))
        S *= 1 - e / n
        gw += e / (n * (n - e)) if n > e else np.inf
        out.append((u, n, e, S, S * S * gw))
    return np.array(out)

def km_at(res, x):
    if len(res) == 0 or x < res[0, 0]: return 1.0
    return res[res[:, 0] <= x][-1, 3]

# ---------------------------------------------------------------
print("[1] 删失让朴素估计有偏：真实寿命 ~ 指数分布，均值 12 个月")
n = 2000
T = rng.exponential(12, n)                        # 真实寿命
entry = rng.uniform(0, 24, n)                     # 在 24 个月内陆续上线
C = 24 - entry                                    # 研究在第 24 个月结束：行政删失
t = np.minimum(T, C); d = (T <= C).astype(int)
print(f"    删失比例 {1 - d.mean():.3f}")
print(f"    朴素均值（把删失时间当作死亡时间）：{t.mean():.2f}")
print(f"    只用观测到死亡的样本：{t[d == 1].mean():.2f}")
lam = d.sum() / t.sum()
print(f"    指数 MLE：λ̂ = 事件数 / 总暴露时间 = {d.sum()} / {t.sum():.1f} = {lam:.5f}，均值 1/λ̂ = {1 / lam:.2f}")
r = km(t, d)
med = r[r[:, 3] <= 0.5][0, 0] if np.any(r[:, 3] <= 0.5) else np.nan
print(f"    KM 中位数 {med:.2f}（真值 12·ln2 = {12 * np.log(2):.2f}）；KM S(12) = {km_at(r, 12):.4f}（真值 e^-1 = {np.exp(-1):.4f}）")
print(f"    朴素：不满 12 个月就删失的也算「没活过」→ 12 个月存活比例 = {np.mean(t >= 12):.4f}；去掉删失 → {np.mean(t[d == 1] >= 12):.4f}")

# ---------------------------------------------------------------
print("\n[2] 手算 Kaplan–Meier：8 个代币（+ 表示删失）")
tt = np.array([2, 3, 4, 4, 6, 7, 9, 10]); dd = np.array([1, 0, 1, 1, 0, 1, 1, 0])
print("    时间：2, 3+, 4, 4, 6+, 7, 9, 10+")
res = km(tt, dd)
print("    t   n_t  d_t   1-d/n     S(t)    Greenwood SE")
for u, nn, e, S, v in res:
    print(f"    {u:<3.0f} {nn:>3.0f}  {e:>3.0f}   {1 - e / nn:.4f}   {S:.4f}   {np.sqrt(v):.4f}")
print(f"    KM 中位数：S 首次 ≤ 0.5 的时间 = {res[res[:, 3] <= 0.5][0, 0]:.0f}")
H = np.cumsum(res[:, 2] / res[:, 1])
print(f"    Nelson–Aalen 累积风险 H(t) = Σ d/n：{H}；exp(-H) = {np.exp(-H)}（与 KM 接近但略大）")
rm = 0; prev_t, prev_S = 0, 1.0
for u, nn, e, S, v in res:
    rm += prev_S * (u - prev_t); prev_t, prev_S = u, S
rm += prev_S * (10 - prev_t)
print(f"    限制平均生存时间 RMST(10) = ∫₀¹⁰ S(t)dt = {rm:.4f}")

# ---------------------------------------------------------------
print("\n[3] 对数秩检验：两组代币（有做市商 vs 无做市商）")
def logrank(t, d, g):
    ut = np.unique(t[d == 1]); O = E = V = 0.0
    for u in ut:
        at = t >= u; n_ = at.sum(); n1 = (at & (g == 1)).sum()
        e_ = ((t == u) & (d == 1)).sum(); o1 = ((t == u) & (d == 1) & (g == 1)).sum()
        O += o1; E += e_ * n1 / n_
        if n_ > 1: V += e_ * (n1 / n_) * (1 - n1 / n_) * (n_ - e_) / (n_ - 1)
    z2 = (O - E) ** 2 / V
    return O, E, V, z2, stats.chi2.sf(z2, 1)
n_g = 150
g = np.r_[np.zeros(n_g), np.ones(n_g)].astype(int)
Tg = np.where(g == 1, rng.exponential(12 / 0.7, 2 * n_g), rng.exponential(12, 2 * n_g))   # 风险比 0.7
Cg = rng.uniform(6, 30, 2 * n_g)
tg = np.minimum(Tg, Cg); dg = (Tg <= Cg).astype(int)
O, E, V, z2, pv = logrank(tg, dg, g)
print(f"    做市商组：观测死亡 O={O:.0f}，期望 E={E:.2f}，方差 V={V:.2f}；χ² = (O−E)²/V = {z2:.3f}，p = {pv:.4f}")
# 功效对比：对数秩 vs 对「观测时间」做 t 检验（忽略删失）
pw_lr = pw_t = 0; R = 400
for rr in range(R):
    Tg = np.where(g == 1, rng.exponential(12 / 0.7, 2 * n_g), rng.exponential(12, 2 * n_g))
    Cg = rng.uniform(6, 30, 2 * n_g); tg = np.minimum(Tg, Cg); dg = (Tg <= Cg).astype(int)
    pw_lr += logrank(tg, dg, g)[4] < 0.05
    pw_t += stats.ttest_ind(tg[g == 1], tg[g == 0]).pvalue < 0.05
print(f"    {R} 次模拟的功效（风险比 0.7，每组 150）：对数秩 {pw_lr / R:.3f}，对观测时间做 t 检验 {pw_t / R:.3f}")

# ---------------------------------------------------------------
print("\n[4] Cox 比例风险模型：Newton–Raphson 最大化偏似然（Breslow 处理并列）")
def cox_fit(t, d, X, iters=30):
    X = np.asarray(X, float); p = X.shape[1]; b = np.zeros(p)
    o = np.argsort(-t); t, d, X = t[o], d[o], X[o]            # 按时间降序，风险集是前缀
    for it in range(iters):
        eta = X @ b; w = np.exp(eta)
        S0 = np.cumsum(w); S1 = np.cumsum(w[:, None] * X, 0); S2 = np.cumsum(w[:, None, None] * X[:, :, None] * X[:, None, :], 0)
        # 并列：同一时间的所有个体都在风险集中 → 取该时间最后一个位置的累计和
        last = np.searchsorted(-t, -t, side="right") - 1
        S0, S1, S2 = S0[last], S1[last], S2[last]
        ll = np.sum(d * (eta - np.log(S0)))
        U = np.sum(d[:, None] * (X - S1 / S0[:, None]), 0)
        I = np.sum(d[:, None, None] * (S2 / S0[:, None, None] - (S1 / S0[:, None])[:, :, None] * (S1 / S0[:, None])[:, None, :]), 0)
        step = np.linalg.solve(I, U); b = b + step
        if np.max(np.abs(step)) < 1e-10: break
    return b, np.sqrt(np.diag(np.linalg.inv(I))), ll, it + 1
n = 1000
x1 = rng.integers(0, 2, n)                    # 是否有做市商
x2 = rng.standard_normal(n)                   # 上线首周成交额（标准化，对数）
beta_true = np.array([-0.5, -0.8])
lam0 = 1 / 12
Tc = rng.exponential(1 / (lam0 * np.exp(beta_true[0] * x1 + beta_true[1] * x2)))
Cc = rng.uniform(0, 36, n)
tc = np.minimum(Tc, Cc); dc = (Tc <= Cc).astype(int)
b, se, ll, its = cox_fit(tc, dc, np.c_[x1, x2])
print(f"    删失比例 {1 - dc.mean():.3f}；{its} 次迭代收敛")
for j, nm in enumerate(["有做市商", "首周成交额"]):
    print(f"    {nm}：β̂ = {b[j]:+.4f}（真值 {beta_true[j]:+.1f}），SE {se[j]:.4f}，风险比 e^β̂ = {np.exp(b[j]):.3f}，95% CI [{np.exp(b[j] - 1.96 * se[j]):.3f}, {np.exp(b[j] + 1.96 * se[j]):.3f}]")
b0, _, ll0, _ = cox_fit(tc, dc, np.c_[x2])
lrt = 2 * (ll - ll0)
print(f"    似然比检验（去掉做市商变量）：2Δℓ = {lrt:.2f}，p = {stats.chi2.sf(lrt, 1):.2e}")
# 一致性指数
def cindex(t, d, risk):
    num = den = 0.0
    for i in range(len(t)):
        if not d[i]: continue
        m = t > t[i]
        den += m.sum(); num += np.sum(risk[i] > risk[m]) + 0.5 * np.sum(risk[i] == risk[m])
    return num / den
risk = np.c_[x1, x2] @ b
print(f"    一致性指数 C = {cindex(tc, dc, risk):.4f}（只用做市商变量：{cindex(tc, dc, x1 * b[0]):.4f}；随机为 0.5）")
# 朴素做法：12 个月内是否死亡的逻辑回归，丢弃 12 个月前就删失的样本
keep = (tc >= 12) | (dc == 1)
yb = ((tc < 12) & (dc == 1)).astype(int)[keep]
from scipy.special import expit
def lognll(w, X, y): z = X @ w; return -np.sum(y * z - np.log1p(np.exp(z)))
Xk = np.c_[np.ones(keep.sum()), x1[keep], x2[keep]]
wl = optimize.minimize(lognll, np.zeros(3), args=(Xk, yb), method="BFGS").x
print(f"    对比：「12 个月内死亡」的逻辑回归（丢弃 {np.sum(~keep)} 个早删失样本）：系数 {wl[1:]}（是对数优势比，不是对数风险比，且丢样本有偏）")

# ---------------------------------------------------------------
print("\n[5] 检查比例风险假设：Schoenfeld 残差与时间的相关")
def schoenfeld(t, d, X, b):
    X = np.asarray(X, float); o = np.argsort(-t); t, d, X = t[o], d[o], X[o]
    w = np.exp(X @ b); S0 = np.cumsum(w); S1 = np.cumsum(w[:, None] * X, 0)
    last = np.searchsorted(-t, -t, side="right") - 1
    xbar = S1[last] / S0[last][:, None]
    m = d == 1
    return t[m], (X - xbar)[m]
ts, rs = schoenfeld(tc, dc, np.c_[x1, x2], b)
for j, nm in enumerate(["有做市商", "首周成交额"]):
    rho, pv = stats.pearsonr(stats.rankdata(ts), rs[:, j])
    print(f"    PH 成立的数据：{nm} 的 Schoenfeld 残差与时间秩的相关 ρ = {rho:+.3f}，p = {pv:.3f}")
# 违反 PH：做市商在前 6 个月大幅降低风险，之后反而略增（做市协议到期）
Tn = np.empty(n)
for i in range(n):
    h1 = lam0 * np.exp(beta_true[1] * x2[i]) * (np.exp(-1.2) if x1[i] else 1.0)
    h2 = lam0 * np.exp(beta_true[1] * x2[i]) * (np.exp(0.3) if x1[i] else 1.0)
    e = rng.exponential(1.0)                                  # 累积风险达到 e 时死亡
    Tn[i] = e / h1 if e / h1 <= 6 else 6 + (e - 6 * h1) / h2
tn = np.minimum(Tn, Cc); dn = (Tn <= Cc).astype(int)
bn, sen, _, _ = cox_fit(tn, dn, np.c_[x1, x2])
ts, rs = schoenfeld(tn, dn, np.c_[x1, x2], bn)
rho, pv = stats.pearsonr(stats.rankdata(ts), rs[:, 0])
print(f"    违反 PH 的数据：做市商 β̂ = {bn[0]:+.3f}（一个「平均」的效应），Schoenfeld ρ = {rho:+.3f}，p = {pv:.2e}")
for lo, hi in [(0, 6), (6, 36)]:
    # 分段拟合：只看 [lo, hi) 内的风险（左截断：t ≥ lo 的个体从 lo 进入）
    m = tn >= lo
    tt_ = np.minimum(tn[m], hi); dd_ = ((tn[m] < hi) & (dn[m] == 1)).astype(int)
    # 左截断：在 [lo, hi) 内所有个体都从 lo 开始处于风险集，Cox 偏似然不受影响（只比较同一时刻的风险集）
    bb, ss, _, _ = cox_fit(tt_, dd_, np.c_[x1[m], x2[m]])
    print(f"      分段 [{lo}, {hi}) 月：做市商 β̂ = {bb[0]:+.3f}（真值 {-1.2 if lo == 0 else 0.3:+.1f}）")

# ---------------------------------------------------------------
print("\n[6] Weibull 参数模型（含删失的极大似然）")
def weib_nll(th, t, d):
    k, lam = np.exp(th)
    z = (t / lam) ** k
    return -np.sum(d * (np.log(k) - np.log(lam) + (k - 1) * np.log(t / lam)) - z)
k_true, lam_true = 0.7, 15.0          # k < 1：风险随时间下降（活下来的代币越来越稳）
Tw = lam_true * rng.weibull(k_true, 1500); Cw = rng.uniform(0, 36, 1500)
tw = np.minimum(Tw, Cw); dw = (Tw <= Cw).astype(int)
th = optimize.minimize(weib_nll, [0.0, np.log(10)], args=(tw, dw), method="BFGS").x
k_h, l_h = np.exp(th)
print(f"    删失比例 {1 - dw.mean():.3f}；k̂ = {k_h:.3f}（真值 0.7），λ̂ = {l_h:.2f}（真值 15）")
print(f"    中位数 λ(ln2)^(1/k)：估计 {l_h * np.log(2) ** (1 / k_h):.2f}，真值 {lam_true * np.log(2) ** (1 / k_true):.2f}；KM 中位数 {km(tw, dw)[km(tw, dw)[:, 3] <= 0.5][0, 0]:.2f}")
print(f"    风险函数 h(t) = (k/λ)(t/λ)^(k-1)：h(1) = {k_h / l_h * (1 / l_h) ** (k_h - 1):.4f}，h(12) = {k_h / l_h * (12 / l_h) ** (k_h - 1):.4f}（递减）")
th_e = np.log(dw.sum() / tw.sum())
print(f"    若错误地假设指数分布：λ̂ = {dw.sum() / tw.sum():.4f}，中位数 {np.log(2) / (dw.sum() / tw.sum()):.2f}")
