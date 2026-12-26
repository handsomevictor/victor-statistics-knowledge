"""F04 高维推断 II：Knockoffs、e 值与随时有效推断。

[1] BH 在相关检验下：FDR 仍受控，但 FDP 的波动随相关性暴涨
[2] 手算高斯 knockoff（p = 2，ρ = 0.6，等相关构造）+ 蒙特卡洛核对联合协方差
[3] 手算 knockoff+ 阈值；硬币翻转引理中的二项恒等式 E[X/(1+m-X)] = 1 - 2^-m
[4] 因子筛选模拟：knockoff+（Lasso 系数差）vs BH（OLS t 检验）vs BH（边际相关）vs 用错 Σ 的 knockoff
[5] e 值：校准函数、e-BH 手算、e-BH / BH / BY 的 FDR 与功效
[6] 偷看：固定界值 1.96、按查看次数 Bonferroni、正态混合似然比（Ville）的第一类错误
[7] 下注检验鞅：上涨日比例 H0: p <= 0.5，固定 λ、混合 λ 的拒绝率与检出时间
[8] 置信序列：手算宽度；整条路径的覆盖率 vs 固定区间
[9] 策略持续监控：夏普 > 0 的下注检验（iid / GARCH）vs 每天做 t 检验
[10] 功效代价：固定样本 z 检验 vs 随时有效检验

只用 numpy / scipy / scikit-learn；全部数据为模拟。
"""
import numpy as np
from scipy import stats
from sklearn.linear_model import Lasso

np.set_printoptions(precision=4, suppress=True)


def bh(p, q):
    """Benjamini–Hochberg：返回拒绝的布尔向量"""
    m = len(p)
    o = np.argsort(p)
    ok = p[o] <= q * np.arange(1, m + 1) / m
    k = np.nonzero(ok)[0].max() + 1 if ok.any() else 0
    rej = np.zeros(m, bool)
    rej[o[:k]] = True
    return rej


def ebh(e, q):
    """e-BH：把 e 值从大到小排序，k = max{k: e_(k) >= m/(k q)}"""
    m = len(e)
    o = np.argsort(-e)
    ok = e[o] >= m / (q * np.arange(1, m + 1))
    k = np.nonzero(ok)[0].max() + 1 if ok.any() else 0
    rej = np.zeros(m, bool)
    rej[o[:k]] = True
    return rej


def kthresh(W, q, offset=1):
    """knockoff（offset=0）/ knockoff+（offset=1）的数据依赖阈值"""
    for t in np.sort(np.abs(W[W != 0])):
        if (offset + np.sum(W <= -t)) / max(1, np.sum(W >= t)) <= q:
            return t
    return np.inf


# ---------- 1. BH 在相关检验下 ----------
print("[1] BH 在等相关 z 统计量下（m=200，m1=20 个信号 μ=3，q=0.1，5000 次）")
rng = np.random.default_rng(401)
m, m1, q = 200, 20, 0.1
mu = np.r_[np.full(m1, 3.0), np.zeros(m - m1)]
print("    ρ     FDR     sd(FDP)   P(FDP>0.2)   功效")
for rho in [0.0, 0.3, 0.6, 0.9]:
    fdp, pw = [], []
    for _ in range(5000):
        z = mu + np.sqrt(rho) * rng.standard_normal() + np.sqrt(1 - rho) * rng.standard_normal(m)
        rej = bh(stats.norm.sf(z), q)
        fdp.append(rej[m1:].sum() / max(rej.sum(), 1))
        pw.append(rej[:m1].mean())
    fdp = np.array(fdp)
    print(f"    {rho:.1f}   {fdp.mean():.4f}   {fdp.std():.4f}    {np.mean(fdp > 0.2):.4f}      {np.mean(pw):.3f}")
print(f"    理论 FDR 上界 q·m0/m = {q * (m - m1) / m:.3f}")

# ---------- 2. 手算高斯 knockoff ----------
print("\n[2] 高斯 knockoff 算例：p=2，Σ=[[1,ρ],[ρ,1]]，ρ=0.6，等相关构造")
rho = 0.6
Sig = np.array([[1, rho], [rho, 1]])
lmin = np.linalg.eigvalsh(Sig).min()
s = min(1.0, 2 * lmin)
D = s * np.eye(2)
Si = np.linalg.inv(Sig)
A = np.eye(2) - Si @ D
V = 2 * D - D @ Si @ D
print(f"    λ_min(Σ) = {lmin:.4f}，s = min(1, 2λ_min) = {s:.4f}，corr(X_j, X̃_j) = 1 - s = {1 - s:.4f}")
print("    Σ^-1 =", Si.round(4).tolist())
print("    条件均值系数 I - Σ^-1 D =", A.round(4).tolist(), " 即 E[X̃|X] = X (I - Σ^-1 D)ᵀ")
print("    条件协方差 2D - D Σ^-1 D =", V.round(4).tolist(), f"（秩 {np.linalg.matrix_rank(V, 1e-9)}）")
G = np.block([[Sig, Sig - D], [Sig - D, Sig]])
print("    目标联合协方差 G =", G.round(4).tolist(), f"；最小特征值 {np.linalg.eigvalsh(G).min():.2e}")
n = 200_000
X = rng.multivariate_normal([0, 0], Sig, size=n)
w, U = np.linalg.eigh(V)
Vh = U @ np.diag(np.sqrt(np.clip(w, 0, None))) @ U.T
Xk = X @ A.T + rng.standard_normal((n, 2)) @ Vh
C = np.cov(np.hstack([X, Xk]).T)
print("    蒙特卡洛（n=200000）的联合协方差：", C.round(3).tolist())
sw = np.hstack([Xk[:, :1], X[:, 1:], X[:, :1], Xk[:, 1:]])  # 交换 X1 与 X̃1
print(f"    交换 X1 与 X̃1 后协方差与原来的最大差 {np.abs(np.cov(sw.T) - C).max():.4f}（可交换性）")

# ---------- 3. knockoff+ 阈值 ----------
print("\n[3] knockoff+ 算例：12 个候选因子的 W 统计量，q = 0.25")
W = np.array([4.1, 3.3, 2.7, 2.2, -1.9, 1.6, 1.2, -0.9, 0.7, -0.5, 0.3, 0.0])
print("    t     #{W<=-t}  #{W>=t}  (1+neg)/pos   neg/pos")
for t in np.sort(np.abs(W[W != 0])):
    ng, ps = np.sum(W <= -t), np.sum(W >= t)
    print(f"    {t:.1f}     {ng}        {ps}       {(1 + ng) / ps:.3f}       {ng / ps:.3f}")
tp, t0 = kthresh(W, 0.25, 1), kthresh(W, 0.25, 0)
print(f"    knockoff+ 阈值 τ+ = {tp}，选出 {np.sum(W >= tp)} 个；knockoff 阈值 τ = {t0}，选出 {np.sum(W >= t0)} 个")
print(f"    q = 0.2 时 knockoff+ 阈值 = {kthresh(W, 0.2, 1)}（一个也选不出：至少需要 1/q = 5 个正的 W 且没有负的）")
for mm in [1, 5, 20]:
    x = np.arange(mm + 1)
    val = np.sum(stats.binom.pmf(x, mm, 0.5) * x / (1 + mm - x))
    print(f"    X ~ Bin({mm}, 1/2)：E[X/(1+{mm}-X)] = {val:.6f}，1 - 2^-{mm} = {1 - 2.0 ** -mm:.6f}")

# ---------- 4. 因子筛选模拟 ----------
print("\n[4] 因子筛选：n=200 天，p=60 个候选因子（AR(1) 相关 ρ），15 个真信号 |β|=0.3，q=0.2，每格 200 次")


def ar1(p, r):
    i = np.arange(p)
    return r ** np.abs(i[:, None] - i[None, :])


def gknock(X, Sig, rng):
    """等相关构造的高斯 model-X knockoff：X̃ | X ~ N(X - X Σ^-1 D, 2D - D Σ^-1 D)"""
    nn, p = X.shape
    s = min(1.0, 2 * np.linalg.eigvalsh(Sig).min())
    Si = np.linalg.inv(Sig)
    Dm = s * np.eye(p)
    Vc = 2 * Dm - Dm @ Si @ Dm
    w, U = np.linalg.eigh(Vc)
    Vh = U @ np.diag(np.sqrt(np.clip(w, 0, None))) @ U.T
    return X - X @ Si @ Dm + rng.standard_normal((nn, p)) @ Vh


def screen(rng, rho, n=200, p=60, k=15, amp=0.3, q=0.2, lam=0.1):
    Sig = ar1(p, rho)
    X = rng.standard_normal((n, p)) @ np.linalg.cholesky(Sig).T
    beta = np.zeros(p)
    S = rng.choice(p, k, replace=False)
    beta[S] = amp * rng.choice([-1, 1], k)
    y = X @ beta + rng.standard_normal(n)
    out = {}
    for name, Xk in [("knockoff+", gknock(X, Sig, rng)), ("knockoff+（Σ 误设为 I）", rng.standard_normal((n, p)))]:
        b = Lasso(alpha=lam, fit_intercept=False, max_iter=10000).fit(np.hstack([X, Xk]), y).coef_
        Wj = np.abs(b[:p]) - np.abs(b[p:])
        out[name] = Wj >= kthresh(Wj, q)
    XtXi = np.linalg.inv(X.T @ X)
    bo = XtXi @ X.T @ y
    r = y - X @ bo
    tt = bo / np.sqrt(r @ r / (n - p) * np.diag(XtXi))
    out["BH（OLS t 检验）"] = bh(2 * stats.t.sf(np.abs(tt), n - p), q)
    rr = X.T @ y / np.sqrt((X ** 2).sum(0) * (y ** 2).sum())
    out["BH（边际相关）"] = bh(2 * stats.t.sf(np.abs(rr * np.sqrt((n - 2) / (1 - rr ** 2))), n - 2), q)
    return {kk: (rej[beta == 0].sum() / max(rej.sum(), 1), rej[beta != 0].mean()) for kk, rej in out.items()}


rng = np.random.default_rng(404)
for rho in [0.0, 0.5, 0.7, 0.9]:
    acc = {}
    for _ in range(200):
        for kk, v in screen(rng, rho).items():
            acc.setdefault(kk, []).append(v)
    print(f"    ρ = {rho}：" + "；".join(f"{kk} FDR {np.mean(v, 0)[0]:.3f} 功效 {np.mean(v, 0)[1]:.3f}" for kk, v in acc.items()))

# ---------- 5. e 值 ----------
print("\n[5] e 值")
for pv in [0.05, 0.01, 0.001]:
    print(f"    p = {pv}：校准 e = κ p^(κ-1)（κ=0.5）= {0.5 * pv ** -0.5:.2f}；e = 1/p 不是合法 e 值（E[1/U] = ∞）")
lam_e = 2.0
zs = np.array([3.2, 2.9, 2.6, 2.1, 1.7, 1.0, 0.3, -0.5])
es = np.exp(lam_e * zs - lam_e ** 2 / 2)
ps = stats.norm.sf(zs)
print("    e-BH 算例：m=8，α=0.2，e_j = exp(2 z_j - 2)（备择 μ=2 对零假设 μ=0 的似然比）")
print("    z    :", zs.tolist())
print("    e    :", es.round(3).tolist())
print("    门槛 m/(kα):", (8 / (0.2 * np.arange(1, 9))).round(2).tolist())
print("    p    :", ps.round(5).tolist())
print("    BH 门槛 kα/m:", (0.2 * np.arange(1, 9) / 8).round(3).tolist())
print(f"    e-BH 拒绝 {ebh(es, 0.2).sum()} 个；BH（用 p 值）拒绝 {bh(ps, 0.2).sum()} 个；BH（用 1/e）拒绝 {bh(1 / es, 0.2).sum()} 个")
from scipy import integrate
print(f"    E_0[e] = ∫ exp(2z-2) φ(z) dz = {integrate.quad(lambda z: np.exp(2 * z - 2) * stats.norm.pdf(z), -12, 14)[0]:.6f}（Z ~ N(0,1)）")
rng = np.random.default_rng(405)
m, m1, q = 200, 20, 0.1
mu = np.r_[np.full(m1, 3.0), np.zeros(m - m1)]
hm = np.sum(1 / np.arange(1, m + 1))
print(f"    模拟：m=200，m1=20，μ=3，q=0.1，e_j=exp(3z_j-4.5)，3000 次；BY 用 q/H_m，H_m = {hm:.3f}")
for rho in [0.0, 0.5, 0.9]:
    res = {"BH": [], "BY": [], "e-BH": []}
    for _ in range(3000):
        z = mu + np.sqrt(rho) * rng.standard_normal() + np.sqrt(1 - rho) * rng.standard_normal(m)
        pv = stats.norm.sf(z)
        for kk, rej in [("BH", bh(pv, q)), ("BY", bh(pv, q / hm)), ("e-BH", ebh(np.exp(3 * z - 4.5), q))]:
            res[kk].append((rej[m1:].sum() / max(rej.sum(), 1), rej[:m1].mean()))
    print(f"    ρ = {rho}：" + "；".join(f"{kk} FDR {np.mean(v, 0)[0]:.4f} 功效 {np.mean(v, 0)[1]:.3f}" for kk, v in res.items()))
pv_chk = stats.norm.sf(mu + rng.standard_normal(m))
for qq in [0.1, q / hm]:
    same = np.array_equal(bh(pv_chk, qq), stats.false_discovery_control(pv_chk) <= qq)
    print(f"    对照 scipy.stats.false_discovery_control（q={qq:.4f}）：手写 BH 的拒绝集合与 scipy 一致：{same}")

# ---------- 6. 偷看 ----------
print("\n[6] 偷看：H0 下 N=1000 个观测，等间隔查看 K 次，双侧 α=0.05，20000 条路径")
rng = np.random.default_rng(406)
N, P = 1000, 20000
S = np.cumsum(rng.standard_normal((P, N)), axis=1)
t = np.arange(1, N + 1)
tau = 0.1
LR = np.exp(tau ** 2 * S ** 2 / (2 * (1 + t * tau ** 2))) / np.sqrt(1 + t * tau ** 2)
print("    K      固定 1.96   Bonferroni(α/K)   正态混合 Λ_t ≥ 20（τ=0.1）")
for K in [1, 2, 5, 20, 100, 1000]:
    idx = np.unique(np.round(np.linspace(N / K, N, K)).astype(int)) - 1
    Z = np.abs(S[:, idx]) / np.sqrt(t[idx])
    c = stats.norm.isf(0.025 / K)
    print(f"    {K:<6} {np.mean((Z > 1.96).any(1)):.4f}      {np.mean((Z > c).any(1)):.4f}            {np.mean((LR[:, idx] >= 20).any(1)):.4f}")

# ---------- 7. 下注检验鞅 ----------
print("\n[7] 下注检验鞅：X_t ∈ {0,1}（上涨日），H0: p ≤ 0.5，M_t = Π(1 + λ(2X_t - 1))，α = 0.05，T = 3000，4000 条路径")
rng = np.random.default_rng(407)
grid = np.linspace(0.02, 0.5, 25)


def bet_paths(p, lams, T=3000, P=4000):
    """X 只取 0/1，所以 log M_t(λ) = U_t ln(1+λ) + D_t ln(1-λ)，U_t、D_t 为累计上涨 / 下跌天数"""
    U = np.cumsum(rng.random((P, T)) < p, axis=1)
    Dn = np.arange(1, T + 1) - U
    return [U * np.log1p(l) + Dn * np.log1p(-l) for l in lams]


def logmeanexp(Ls):
    mx = np.max(Ls, axis=0)
    return mx + np.log(np.mean([np.exp(L - mx) for L in Ls], axis=0))


for p in [0.5, 0.45, 0.55, 0.6]:
    Ls = bet_paths(p, np.r_[0.1, grid])
    fixed, mix = Ls[0], logmeanexp(Ls[1:])
    thr = np.log(20)
    out = []
    for nm, L in [("固定 λ=0.1", fixed), ("混合 λ∈[0.02,0.5]", mix)]:
        hit = (L >= thr).any(1)
        ft = np.where(hit, (L >= thr).argmax(1) + 1, np.nan)
        out.append(f"{nm}：拒绝率 {hit.mean():.4f}" + (f"，检出时间中位数 {np.nanmedian(ft):.0f}" if hit.mean() > 0.5 else ""))
    print(f"    p = {p}：" + "；".join(out))
for p in [0.55, 0.6]:
    g = lambda l: p * np.log1p(l) + (1 - p) * np.log1p(-l)
    ls = 2 * p - 1
    print(f"    p = {p}：增长率 g(λ) = p ln(1+λ) + (1-p) ln(1-λ)；Kelly λ* = 2p-1 = {ls:.2f}，g(λ*) = {g(ls):.5f}，"
          f"log(20)/g(λ*) = {np.log(20) / g(ls):.0f}；g(0.1) = {g(0.1):.5f}，log(20)/g(0.1) = {np.log(20) / g(0.1):.0f}")

# ---------- 8. 置信序列 ----------
print("\n[8] 置信序列（正态混合，σ=1，α=0.05）")


def cs_half(t, tau, a=0.05):
    return np.sqrt((t + 1 / tau ** 2) * (2 * np.log(1 / a) + np.log(1 + t * tau ** 2))) / t


tau = 0.2
print(f"    t=100，τ=0.2：1+tτ² = {1 + 100 * tau ** 2:.2f}，(t+1/τ²) = {100 + 1 / tau ** 2:.1f}，2ln(1/α) = {2 * np.log(20):.4f}，ln(1+tτ²) = {np.log(5):.4f}")
print(f"    置信序列半宽 = {cs_half(100, tau):.4f}；固定 95% 区间半宽 1.96/√100 = {1.96 / 10:.4f}；比值 {cs_half(100, tau) / 0.196:.3f}")
for tt in [10, 100, 1000, 10000]:
    print(f"    t = {tt:<6} CS 半宽 {cs_half(tt, tau):.4f}   固定区间 {1.96 / np.sqrt(tt):.4f}   比值 {cs_half(tt, tau) * np.sqrt(tt) / 1.96:.3f}")
rng = np.random.default_rng(408)
T, P = 2000, 4000
Xs = rng.standard_normal((P, T))
xb = np.cumsum(Xs, 1) / np.arange(1, T + 1)
tt = np.arange(1, T + 1)
miss_ci = (np.abs(xb) > 1.96 / np.sqrt(tt)).any(1).mean()
miss_cs = (np.abs(xb) > cs_half(tt, tau)).any(1).mean()
miss_ci_end = (np.abs(xb[:, -1]) > 1.96 / np.sqrt(T)).mean()
print(f"    {P} 条路径（T={T}）：固定区间在某个 t 未覆盖真值的比例 {miss_ci:.4f}；只看 t=T 的未覆盖率 {miss_ci_end:.4f}；置信序列整条路径未覆盖 {miss_cs:.4f}")
xb2 = xb * 1.3  # 真实 σ = 1.3，但置信序列仍按 σ = 1 计算
print(f"    条件不满足：真实 σ = 1.3 而按 σ = 1 构造，置信序列整条路径未覆盖 {(np.abs(xb2) > cs_half(tt, tau)).any(1).mean():.4f}")

# ---------- 9. 策略持续监控 ----------
print("\n[9] 策略持续监控：日收益 r_t，年化波动 50%，单日 |r| ≤ c = 0.25（风控），H0: E[r_t | 过去] ≤ 0")
rng = np.random.default_rng(409)
sd_d = 0.5 / np.sqrt(365)
lams = np.linspace(0.25, 3.75, 15)  # 0 < λ < 1/c = 4，保证 1 + λ r > 0
T, P = 1460, 2000


def returns(SR, garch):
    mu_d = SR * sd_d / np.sqrt(365)
    eps = rng.standard_normal((P, T))
    if not garch:
        r = mu_d + sd_d * eps
    else:
        a, b = 0.10, 0.88
        om = sd_d ** 2 * (1 - a - b)
        h = np.full(P, sd_d ** 2)
        r = np.empty((P, T))
        prev = np.zeros(P)
        for t_ in range(T):
            h = om + a * prev ** 2 + b * h
            r[:, t_] = mu_d + np.sqrt(h) * eps[:, t_]
            prev = r[:, t_] - mu_d
    return np.clip(r, -0.25, 0.25)


def monitor(r, a=0.05):
    logM = logmeanexp([np.cumsum(np.log1p(l * r), axis=1) for l in lams])  # 15 个固定 λ 的财富取平均
    hit = (logM >= np.log(1 / a))
    det = hit.any(1)
    first = np.where(det, hit.argmax(1) + 1, np.nan)
    d = np.arange(1, T + 1)
    m_ = np.cumsum(r, 1) / d
    sdv = np.sqrt(np.maximum(np.cumsum(r ** 2, 1) / d - m_ ** 2, 1e-12))
    tst = m_ / sdv * np.sqrt(d)
    naive = (tst[:, 29:] > stats.norm.isf(a)).any(1)
    return det.mean(), np.nanmedian(first) if det.mean() > 0.5 else np.nan, naive.mean()



print("    模型      年化夏普   下注检验鞅 4 年内拒绝率   检出天数中位数   每天 t 检验（第 30 天起）拒绝率")
for garch in [False, True]:
    for SR in [0.0, 1.0, 2.0, 3.0]:
        rate, med, nv = monitor(returns(SR, garch))
        print(f"    {'GARCH' if garch else 'iid  '}     {SR:.1f}        {rate:.4f}                  {med:>6.0f}           {nv:.4f}")
print(f"    最优固定 λ 的近似检出天数 2·365·ln(20)/SR² ：SR=2 → {2 * 365 * np.log(20) / 4:.0f} 天，SR=3 → {2 * 365 * np.log(20) / 9:.0f} 天")
print(f"    Kelly 杠杆 λ* = μ/σ² = SR/σ_年 = 2·SR：SR=2 → 4（正好等于 1/c）")

# ---------- 10. 功效代价 ----------
print("\n[10] 功效代价：X ~ N(δ,1)，双侧 α=0.05；固定样本 z 检验（只在 n 看一次）vs 正态混合（τ=0.2，随时看）")
rng = np.random.default_rng(410)
T, P = 3000, 4000
tt = np.arange(1, T + 1)


def stop_times(dl, tau=0.2):
    first = np.full(P, T + 1)
    for b in range(0, P, 1000):  # 分块，省内存
        Sx = np.cumsum(rng.standard_normal((1000, T)) + dl, 1)
        hit = tau ** 2 * Sx ** 2 / (2 * (1 + tt * tau ** 2)) - 0.5 * np.log1p(tt * tau ** 2) >= np.log(20)
        first[b:b + 1000] = np.where(hit.any(1), hit.argmax(1) + 1, T + 1)
    return first


ST = {dl: stop_times(dl) for dl in [0.1, 0.2, 0.3, 0.5]}
for dl, first in ST.items():
    row = []
    for nn in [100, 300, 1000]:
        fx = stats.norm.cdf(dl * np.sqrt(nn) - 1.96) + stats.norm.cdf(-dl * np.sqrt(nn) - 1.96)
        row.append(f"n={nn}: 固定 {fx:.3f} / 随时 {np.mean(first <= nn):.3f}")
    print(f"    δ={dl}：" + "；".join(row))
print("    同口径比较（两者功效都为 80%）：固定样本需 n80；序贯截断在 N_cap（使 P(τ ≤ N_cap) = 0.8），期望样本量 E[min(τ, N_cap)]")
for dl, first in ST.items():
    nf = int(np.ceil(((1.96 + 0.8416) / dl) ** 2))
    cap = int(np.quantile(first, 0.8))
    print(f"    δ={dl}：固定 n80 = {nf}；序贯上限 N_cap = {cap}（{cap / nf:.2f} 倍）；序贯期望样本量 {np.minimum(first, cap).mean():.0f}")
nf0 = int(np.ceil(((1.96 + 0.8416) / 0.1) ** 2))
cap0 = int(np.quantile(ST[0.1], 0.8))
print(f"    按最小可检测效应 δ0 = 0.1 设计：固定样本 n = {nf0}；序贯上限 {cap0}")
for dl in [0.1, 0.2, 0.3, 0.5]:
    f = ST[dl]
    fx = stats.norm.cdf(dl * np.sqrt(nf0) - 1.96) + stats.norm.cdf(-dl * np.sqrt(nf0) - 1.96)
    print(f"      真实 δ={dl}：固定设计用满 {nf0}、功效 {fx:.3f}；序贯功效 {np.mean(f <= cap0):.3f}，停止时间中位数 {np.median(np.minimum(f, cap0)):.0f}，期望样本量 {np.minimum(f, cap0).mean():.0f}")


def cs_tightest_t(tau, a=0.05):
    ts = np.unique(np.round(np.logspace(0, 6, 4000)))
    return ts[np.argmin(cs_half(ts, tau, a) * np.sqrt(ts))]


taus = np.linspace(0.01, 1, 9901)
best = taus[np.argmin([cs_half(400, x) for x in taus])]
la = 2 * np.log(20)
print(f"    t0 = 400 处半宽最小的 τ* = {best:.4f}；Howard 等的近似 √((2ln(1/α)+ln(2ln(1/α)+1))/t0) = {np.sqrt((la + np.log(la + 1)) / 400):.4f}；√(8/t0) = {np.sqrt(8 / 400):.4f}")
print(f"    τ = 0.05 时宽度比最小的 t ≈ {cs_tightest_t(0.05):.0f}；τ = 0.2 时 ≈ {cs_tightest_t(0.2):.0f}")
