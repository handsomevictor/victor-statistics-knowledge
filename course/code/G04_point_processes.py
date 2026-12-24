"""G04 点过程与 Hawkes 过程：计数过程与条件强度、补偿量与鞅、非齐次泊松与稀疏化、
Hawkes 的分支结构（Borel 簇规模、爆炸）、极大似然（解析梯度 + 观测信息）、EM（分支结构作潜变量）、
时间重标定定理与 KS 检验、多元 Hawkes 与交叉激发、Hawkes + CUSUM 区分外生冲击与内生级联。

只用 numpy / scipy / scikit-learn。所有数据均为模拟，参数是量级假设（不是任何交易所的真实数值）。
时间单位：除第 [8] 节（秒）外均为分钟。单线程 CPU 时间 13–42 秒（视机器负载）。
"""
import math
import numpy as np
from scipy import optimize, stats, integrate, special
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(2026)


# ---------------------------------------------------------------- 工具函数
def hawkes_branch(mu, n, beta, T, rng, burn=0.0, labels=False):
    """分支（簇）表示模拟指数核 Hawkes：移民 ~ Pois(μ)，每个事件生 Pois(n) 个子代，延迟 ~ Exp(β)。
    在 [-burn, T] 上模拟、只返回 [0, T] 内的事件（burn > 0 时近似平稳）。"""
    t0 = -burn
    m = rng.poisson(mu * (T - t0))
    times = list(rng.uniform(t0, T, m))
    gen = [0] * m
    root = list(range(m))
    k = 0
    while k < len(times):
        c = rng.poisson(n)
        if c:
            ch = times[k] + rng.exponential(1 / beta, c)
            for x in ch:
                if x < T:
                    times.append(x); gen.append(gen[k] + 1); root.append(root[k])
        k += 1
    times, gen, root = np.array(times), np.array(gen), np.array(root)
    keep = times >= 0
    o = np.argsort(times[keep])
    if labels:
        return times[keep][o], gen[keep][o], root[keep][o]
    return times[keep][o]


def hawkes_ogata(mu, alpha, beta, T, rng):
    """Ogata 稀疏化：当前强度（事件后瞬间）是到下一个事件前的上界。"""
    t, S, out = 0.0, 0.0, []
    se, unif, ex = rng.standard_exponential, rng.random, math.exp   # 与 exponential(1/λ̄)、uniform() 取值完全相同，只为提速
    while True:
        lam_bar = mu + alpha * S
        w = 1 / lam_bar * se()
        t += w
        if t > T:
            break
        S *= ex(-beta * w)
        if unif() * lam_bar <= mu + alpha * S:
            out.append(t); S += 1.0
    return np.array(out)


def lag_sums(t, beta, block=500.0):
    """A_i = Σ_{j<i} e^{-β(t_i-t_j)}，B_i = Σ_{j<i} (t_i-t_j) e^{-β(t_i-t_j)}，O(N) 向量化。
    与递推 A_i = e^{-βΔ_i}(A_{i-1}+1) 等价；为避免 e^{βt} 溢出，按 β·(时长) ≤ block 分段，段内以段起点为原点做前缀和。"""
    t = np.asarray(t, float); n = len(t); A = np.zeros(n); B = np.zeros(n)
    if n == 0:
        return A, B
    L = block / beta
    seg = np.floor((t - t[0]) / L).astype(int)
    a_c, b_c, t_c = 0.0, 0.0, t[0]                 # 上一段末尾「事件后瞬间」的 A、B 及其时刻
    for sg in np.unique(seg):
        idx = np.flatnonzero(seg == sg); x = t[idx]; a = x[0]
        u = x - a; e = np.exp(beta * u)
        dec = np.exp(-beta * u)
        S0 = np.concatenate([[0.0], np.cumsum(e)[:-1]])           # Σ_{j<i, 同段} e^{β u_j}
        S1 = np.concatenate([[0.0], np.cumsum(u * e)[:-1]])       # Σ_{j<i, 同段} u_j e^{β u_j}
        g = np.exp(-beta * (a - t_c))                             # 前面各段的贡献衰减到段起点
        Aprev, Bprev = a_c * g, (b_c + (a - t_c) * a_c) * g
        A[idx] = dec * (Aprev + S0)
        B[idx] = dec * (Bprev + u * Aprev + u * S0 - S1)
        a_c, b_c, t_c = A[idx[-1]] + 1.0, B[idx[-1]], x[-1]      # 把最后一个事件自身计入
    return A, B


def loglik(th, t, T, grad=False):
    mu, al, be = th
    A, B = lag_sums(t, be)
    lam = mu + al * A
    E = np.exp(-be * (T - t))
    ll = np.sum(np.log(lam)) - mu * T - al / be * np.sum(1 - E)
    if not grad:
        return ll
    g = np.array([np.sum(1 / lam) - T,
                  np.sum(A / lam) - np.sum(1 - E) / be,
                  -al * np.sum(B / lam) + al / be**2 * np.sum(1 - E) - al / be * np.sum((T - t) * E)])
    return ll, g


def fit_mle(t, T, x0=None):
    """单起点 L-BFGS-B。注意：Hawkes 似然可能多峰（例如季节性数据上常数基线模型有「低 n、大 β」与「高 n、小 β」两个局部最优），
    实际使用时应从多个起点出发、取 ℓ 最大者；本脚本的数据都是单指数核平稳 Hawkes，单起点已核对与 Nelder–Mead 一致。"""
    x0 = np.array(x0 if x0 is not None else [0.5 * len(t) / T, 0.5, 1.0])
    f = lambda th: tuple(-v for v in loglik(th, t, T, grad=True))
    r = optimize.minimize(f, x0, jac=True, method="L-BFGS-B", bounds=[(1e-8, None), (0.0, None), (1e-4, None)])
    return r.x, -r.fun


def obs_info(th, t, T, h=1e-5):
    """观测信息：解析梯度的中心差分。"""
    H = np.zeros((3, 3))
    for j in range(3):
        e = np.zeros(3); e[j] = h * max(1.0, abs(th[j]))
        H[:, j] = (loglik(th + e, t, T, True)[1] - loglik(th - e, t, T, True)[1]) / (2 * e[j])
    return -(H + H.T) / 2


def rescale(t, mu, al, be):
    """时间重标定：τ_i = Λ(t_i) − Λ(t_{i-1})（第一个从 0 起算）。"""
    A, _ = lag_sums(t, be)
    tp = np.concatenate([[0.0], t[:-1]])
    Ap1 = np.concatenate([[0.0], A[:-1] + 1.0])            # t_{i-1} 事件后瞬间的 Σ e^{...}
    Ap1[0] = 0.0
    d = t - tp
    return mu * d + al / be * Ap1 * (1 - np.exp(-be * d))


def em(t, T, th0, iters=200, tol=1e-10):
    """EM：E 步算分支概率 p_ij；M 步 μ 闭式，n 对给定 β 闭式、代入后对 β 一维求根（含边界项，保证 ℓ 单调不减）。"""
    mu, n, be = th0
    t = np.asarray(t); N = len(t)
    D = t[:, None] - t[None, :]
    low = np.tril(np.ones((N, N), bool), -1)
    path = []
    for _ in range(iters):
        K = np.where(low, n * be * np.exp(-be * np.where(low, D, 0.0)), 0.0)
        lam = mu + K.sum(1)
        ll = np.sum(np.log(lam)) - mu * T - n * np.sum(1 - np.exp(-be * (T - t)))
        path.append((mu, n, be, ll))
        P = K / lam[:, None]; p0 = mu / lam
        mu = p0.sum() / T
        off = P.sum(); dd = (P * np.where(low, D, 0.0)).sum()
        s = T - t
        # 对 β 的 M 步：Σp_ij(1/β − d_ij) − n(β) Σ s_j e^{−β s_j} = 0，n(β) 为给定 β 时的闭式解
        n_new = lambda b: off / np.sum(1 - np.exp(-b * s))
        g = lambda b: off / b - dd - n_new(b) * np.sum(s * np.exp(-b * s))
        lo, hi = 1e-6, 1e3
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            if g(mid) > 0: lo = mid
            else: hi = mid
        be = np.sqrt(lo * hi); n = n_new(be)
        if len(path) > 2 and abs(path[-1][3] - path[-2][3]) < tol:
            break
    return np.array(path), p0


def fano_theory(n, beta, w):
    k = beta * (1 - n)
    return 1 + (1 / (1 - n) ** 2 - 1) * (1 - (1 - np.exp(-k * w)) / (k * w))


def EN_theory(mu_, al_, be_, s):
    """从空历史开始的 E N(s) = ∫₀ˢ m(u)du，m' = βμ + (α−β)m，m(0)=μ。"""
    if abs(al_ - be_) < 1e-12:
        return mu_ * s + mu_ * be_ * s ** 2 / 2
    c = mu_ * be_ / (be_ - al_)
    return c * s + (mu_ - c) / (al_ - be_) * (np.exp((al_ - be_) * s) - 1)


# ---------------------------------------------------------------- [1]
print("[1] 平均强度 Λ = 1 次/分钟，60 分钟窗口，朴素泊松区间 N/T ± 1.96√N/T 的覆盖率（2000 次）")
print("    n      Var N/E N   理论 Fano   覆盖率   理论 2Φ(1.96/√F)−1")
for n in [0.0, 0.3, 0.6, 0.8]:
    cnt = np.array([len(hawkes_branch(1 - n, n, 1.0, 60.0, rng, burn=60 / (1 - n) + 20)) for _ in range(2000)])
    lo = (cnt - 1.96 * np.sqrt(cnt)) / 60; hi = (cnt + 1.96 * np.sqrt(cnt)) / 60
    F = fano_theory(n, 1.0, 60.0) if n > 0 else 1.0
    print(f"    {n:.1f}    {cnt.var() / cnt.mean():8.3f}    {F:7.3f}     {np.mean((lo <= 1) & (1 <= hi)):.3f}    {2 * stats.norm.cdf(1.96 / np.sqrt(F)) - 1:.3f}")

# ---------------------------------------------------------------- [2]
print("\n[2] 补偿量与鞅：Hawkes μ=0.4, α=0.6, β=1（n=0.6），从空历史开始，T=60；4000 条路径")
mu, al, be, T = 0.4, 0.6, 1.0, 60.0
NT, LT = [], []
for _ in range(4000):
    t = hawkes_ogata(mu, al, be, T, rng)
    NT.append(len(t)); LT.append(mu * T + al / be * np.sum(1 - np.exp(-be * (T - t))))
NT, LT = np.array(NT), np.array(LT); M = NT - LT
print(f"    E N(T) = {NT.mean():.3f}，E Λ(T) = {LT.mean():.3f}，理论 E N(T) = ∫m = {EN_theory(mu, al, be, T):.3f}")
print(f"    鞅 M = N − Λ：均值 {M.mean():.4f}（理论 0），E M² = {np.mean(M**2):.3f}，E Λ(T) = {LT.mean():.3f}（理论两者相等）")

# ---------------------------------------------------------------- [3]
print("\n[3] 非齐次泊松与稀疏化")
lam_ex = lambda t: 1 + t / 2
cand = np.array([0.4, 1.1, 1.5, 2.6, 3.3]); u = np.array([0.55, 0.20, 0.70, 0.62, 0.95])
acc = u <= lam_ex(cand) / 3
print("    算例 1：λ(t)=1+t/2，[0,4] 小时，上界 λ̄=3")
for c, uu, a in zip(cand, u, acc):
    print(f"      候选 t={c:.1f}：λ/λ̄ = {lam_ex(c) / 3:.4f}，u = {uu:.2f} → {'接受' if a else '拒绝'}")
print(f"      E N = ∫λ = {integrate.quad(lam_ex, 0, 4)[0]:.1f}，候选数期望 λ̄T = 12，接受率 = {integrate.quad(lam_ex, 0, 4)[0] / 12:.4f}")
lam_day = lambda t: 20 * (1 + 0.6 * np.cos(2 * np.pi * (t - 15) / 24))         # 每小时成交笔数的季节性（假设）
Lday = integrate.quad(lam_day, 0, 24)[0]


def thin(lam, lbar, T, rng):
    c = np.sort(rng.uniform(0, T, rng.poisson(lbar * T)))
    return c[rng.uniform(size=len(c)) * lbar <= lam(c)], len(c)


cnts, ac = [], []
for _ in range(3000):
    x, nc = thin(lam_day, 32.0, 24.0, rng); cnts.append(len(x)); ac.append(len(x) / nc)
print(f"    日内季节性 λ(t)=20[1+0.6cos(2π(t−15)/24)]，∫λ = {Lday:.1f}：λ̄=32 时 N 均值 {np.mean(cnts):.2f}、方差 {np.var(cnts):.2f}，接受率 {np.mean(ac):.4f}（理论 {Lday / (32 * 24):.4f}）")
cnts2 = [len(thin(lam_day, 25.0, 24.0, rng)[0]) for _ in range(3000)]
Ltr = integrate.quad(lambda t: min(lam_day(t), 25.0), 0, 24, limit=200)[0]
print(f"    上界不够（λ̄=25 < max λ=32）：N 均值 {np.mean(cnts2):.2f}，等于 ∫min(λ,25) = {Ltr:.2f}，而不是 {Lday:.0f}")
x, _ = thin(lam_day, 32.0, 24.0 * 5, rng)                  # 5 天数据，拟合 λ(t) = c[1 + A cos(2π(t−φ)/24)]
# 整数天上 ∫λ = cT 与 A、φ 无关，所以 ĉ = N/T 是闭式；A、φ 用数值优化
nll = lambda p: -np.sum(np.log1p(p[0] * np.cos(2 * np.pi * (x - p[1]) / 24))) if abs(p[0]) < 1 else np.inf
r = optimize.minimize(nll, [0.3, 12.0], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10})
print(f"    非齐次泊松 MLE（5 天，{len(x)} 个事件）：ĉ = N/T = {len(x) / 120:.3f}（真值 20），Â = {r.x[0]:.3f}（真值 0.6），φ̂ = {r.x[1] % 24:.2f} 点（真值 15）")

# ---------------------------------------------------------------- [4]
print("\n[4] 分支结构：μ=0.3，n=0.6，β=1（算例 2），模拟 20000 分钟")
mu, n, be, T = 0.3, 0.6, 1.0, 20000.0
t, g, root = hawkes_branch(mu, n, be, T, rng, burn=0.0, labels=True)
print(f"    平均强度 {len(t) / T:.4f}（理论 μ/(1−n) = {mu / (1 - n):.4f}）；移民占比 {np.mean(g == 0):.4f}（理论 1−n = {1 - n:.2f}）")
inner = (t > 200) & (t < T - 200)
sizes = np.bincount(root[np.isin(root, root[(g == 0) & inner])])
sizes = sizes[sizes > 0]
borel = lambda k, n: np.exp(-n * k + (k - 1) * np.log(n * k) - special.gammaln(k + 1))
print(f"    簇规模（{len(sizes)} 个簇）：P(S=1) {np.mean(sizes == 1):.4f}（Borel {borel(1, n):.4f}），P(S=2) {np.mean(sizes == 2):.4f}（{borel(2, n):.4f}），"
      f"P(S=3) {np.mean(sizes == 3):.4f}（{borel(3, n):.4f}），P(S≥4) {np.mean(sizes >= 4):.4f}（{1 - borel(1, n) - borel(2, n) - borel(3, n):.4f}）")
print(f"    簇规模均值 {sizes.mean():.3f}（理论 1/(1−n) = {1 / (1 - n):.3f}），方差 {sizes.var():.3f}（理论 n/(1−n)³ = {n / (1 - n) ** 3:.3f}），最大簇 {sizes.max()}")
t2 = hawkes_ogata(mu, n * be, be, T, rng)
w = 10.0
c1 = np.histogram(t, bins=np.arange(0, T + w, w))[0]; c2 = np.histogram(t2, bins=np.arange(0, T + w, w))[0]
print(f"    分支模拟 vs Ogata 模拟：平均强度 {len(t) / T:.4f} vs {len(t2) / T:.4f}；10 分钟窗口 Fano {c1.var() / c1.mean():.3f} vs {c2.var() / c2.mean():.3f}（理论 {fano_theory(n, be, w):.3f}）")
for n_ in [0.9, 1.0, 1.1]:
    reps = np.array([len(hawkes_ogata(0.3, n_, 1.0, 60.0, rng)) for _ in range(400)])
    print(f"    n = {n_:.1f}，从空历史开始 60 分钟：E N = {reps.mean():8.1f}（理论 ∫m = {EN_theory(0.3, n_, 1.0, 60.0):8.1f}），中位数 {np.median(reps):6.0f}，P(N > 300) = {np.mean(reps > 300):.3f}")

# ---------------------------------------------------------------- [5]
print("\n[5] 极大似然：μ=0.3，α=0.6，β=1（n=0.6），T=1000 分钟")
th_true = np.array([0.3, 0.6, 1.0])
t5 = hawkes_branch(0.3, 0.6, 1.0, 1000.0, rng, burn=100.0)
thh, llh = fit_mle(t5, 1000.0)
I = obs_info(thh, t5, 1000.0); C = np.linalg.inv(I); se = np.sqrt(np.diag(C))
gn = np.array([0, 1 / thh[2], -thh[1] / thh[2] ** 2]); se_n = np.sqrt(gn @ C @ gn)
print(f"    事件数 {len(t5)}；μ̂ = {thh[0]:.4f} ± {se[0]:.4f}，α̂ = {thh[1]:.4f} ± {se[1]:.4f}，β̂ = {thh[2]:.4f} ± {se[2]:.4f}，n̂ = {thh[1] / thh[2]:.4f} ± {se_n:.4f}（delta 方法）")
print(f"    corr(α̂, β̂) = {C[1, 2] / (se[1] * se[2]):.3f}")
J = np.array([[1, 0, 0], [0, 1 / thh[2], -thh[1] / thh[2] ** 2], [0, 0, 1]]); C2 = J @ C @ J.T; s2 = np.sqrt(np.diag(C2))
print(f"    换成 (μ, n, β) 参数化：corr(n̂, β̂) = {C2[1, 2] / (s2[1] * s2[2]):.3f}，但 corr(μ̂, n̂) = {C2[0, 1] / (s2[0] * s2[1]):.3f}（原参数化 corr(μ̂, α̂) = {C[0, 1] / (se[0] * se[1]):.3f}）")
r_nm = optimize.minimize(lambda p: -loglik(np.exp(p), t5, 1000.0), np.log([0.5, 0.5, 2.0]), method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 5000})
print(f"    对照：Nelder–Mead（对数参数）ℓ = {-r_nm.fun:.4f}，L-BFGS-B（解析梯度）ℓ = {llh:.4f}；参数最大差 {np.max(np.abs(np.exp(r_nm.x) - thh)):.2e}")
eps = 1e-6
num = np.array([(loglik(thh + eps * np.eye(3)[j], t5, 1000.0) - loglik(thh - eps * np.eye(3)[j], t5, 1000.0)) / (2 * eps) for j in range(3)])
print(f"    解析梯度 vs 数值梯度（在 θ̂ 处，都应 ≈ 0）：{np.round(loglik(thh, t5, 1000.0, True)[1], 5)} vs {np.round(num, 5)}")
for n_true, Tn in [(0.6, 1000.0), (0.6, 200.0), (0.05, 1000.0)]:
    cov, nh = [], []
    for _ in range(200):
        tt = hawkes_branch(0.3, n_true, 1.0, Tn, rng, burn=100.0)
        th_, _ = fit_mle(tt, Tn, x0=[0.3, 0.3, 1.0])
        try:
            C_ = np.linalg.inv(obs_info(th_, tt, Tn)); g_ = np.array([0, 1 / th_[2], -th_[1] / th_[2] ** 2]); s_ = np.sqrt(max(g_ @ C_ @ g_, 0))
        except np.linalg.LinAlgError:
            s_ = np.nan
        nh.append(th_[1] / th_[2]); cov.append(abs(th_[1] / th_[2] - n_true) <= 1.96 * s_)
    nh = np.array(nh)
    print(f"    真实 n = {n_true}，T = {Tn:.0f}：n̂ 均值 {nh.mean():.3f}、SD {nh.std():.3f}；Wald 95% 区间覆盖率 {np.mean(cov):.3f}；n̂ < 0.01 的比例 {np.mean(nh < 0.01):.3f}")

# ---------------------------------------------------------------- [6]
print("\n[6] EM：分支结构作潜变量")
te = np.array([0.5, 1.0, 1.2, 3.0]); Te = 4.0
mu, n, be = 0.5, 0.4, 2.0
D = te[:, None] - te[None, :]
K = np.where(D > 0, n * be * np.exp(-be * np.where(D > 0, D, 0)), 0.0)
lam = mu + K.sum(1); P = K / lam[:, None]; p0 = mu / lam
print("    算例 3：μ=0.5，α=0.8，β=2（n=0.4），事件 0.5, 1.0, 1.2, 3.0，T=4")
for i in range(4):
    print(f"      t={te[i]:.1f}：λ = {lam[i]:.4f}，p_i0 = {p0[i]:.4f}，" + "，".join(f"p_i{j + 1} = {P[i, j]:.4f}" for j in range(i)))
off = P.sum(); s = Te - te; dd = (P * np.where(D > 0, D, 0)).sum()
print(f"      M 步：μ_new = Σp_i0 / T = {p0.sum():.4f} / 4 = {p0.sum() / Te:.4f}；子代期望数 Σp_ij = {off:.4f}")
print(f"      n_new（β 暂取 2）= {off:.4f} / Σ(1−e^(−β(T−t_j))) = {off:.4f} / {np.sum(1 - np.exp(-2 * s)):.4f} = {off / np.sum(1 - np.exp(-2 * s)):.4f}")
print(f"      β 的近似 M 步（忽略边界项）Σp_ij / Σp_ij(t_i−t_j) = {off:.4f} / {dd:.4f} = {off / dd:.4f}")
path, _ = em(te, Te, (0.5, 0.4, 2.0), iters=1)
path2, _ = em(te, Te, (0.5, 0.4, 2.0), iters=2)
print(f"      精确 M 步（含边界项：n 的闭式代入后对 β 一维求根）：μ = {path2[1, 0]:.4f}，n = {path2[1, 1]:.4f}，β = {path2[1, 2]:.4f}；ℓ 从 {path2[0, 3]:.4f} 升到 {path2[1, 3]:.4f}")
t6, g6, r6 = hawkes_branch(0.3, 0.6, 1.0, 800.0, rng, burn=100.0, labels=True)
path, p0 = em(t6, 800.0, (0.5 * len(t6) / 800, 0.3, 2.0), iters=500, tol=1e-9)
thm, llm = fit_mle(t6, 800.0)
print(f"    模拟数据（{len(t6)} 个事件，T=800）：EM {len(path)} 步收敛，μ={path[-1, 0]:.4f}，n={path[-1, 1]:.4f}，β={path[-1, 2]:.4f}，ℓ={path[-1, 3]:.4f}")
print(f"    直接 MLE：μ={thm[0]:.4f}，n={thm[1] / thm[2]:.4f}，β={thm[2]:.4f}，ℓ={llm:.4f}；EM 的 ℓ 单调不减：{bool(np.all(np.diff(path[:, 3]) > -1e-9))}")
print(f"    ℓ 前 5 步：{np.round(path[:5, 3], 3)}；达到 MLE 的 ℓ 差 < 0.01 用了 {int(np.argmax(path[:, 3] > llm - 0.01)) + 1} 步")
imm = (g6 == 0).astype(int)
print(f"    用 p_i0 区分移民 / 子代：AUC = {roc_auc_score(imm, p0):.3f}；真移民的平均 p_i0 = {p0[imm == 1].mean():.3f}，真子代 = {p0[imm == 0].mean():.3f}；Σp_i0 / N = {p0.mean():.3f}（真移民占比 {imm.mean():.3f}）")

# ---------------------------------------------------------------- [7]
print("\n[7] 时间重标定与 KS 检验")
t7 = hawkes_branch(0.3, 0.6, 1.0, 1000.0, rng, burn=100.0)
th7, _ = fit_mle(t7, 1000.0)
print(f"    Hawkes 数据（{len(t7)} 个事件）：真参数重标定 KS p = {stats.kstest(rescale(t7, 0.3, 0.6, 1.0), 'expon').pvalue:.3f}；"
      f"MLE 参数 KS p = {stats.kstest(rescale(t7, *th7), 'expon').pvalue:.3f}；泊松（λ̂=N/T）KS p = {stats.kstest(np.diff(np.r_[0, t7]) * len(t7) / 1000, 'expon').pvalue:.2e}")


def hawkes_branch_2exp(mu, n1, b1, n2, b2, T, rng, burn):
    """双指数核：快核（n1, β1）+ 慢核（n2, β2）。"""
    m = rng.poisson(mu * (T + burn)); times = list(rng.uniform(-burn, T, m)); k = 0
    while k < len(times):
        for nn, bb in [(n1, b1), (n2, b2)]:
            c = rng.poisson(nn)
            for x in times[k] + rng.exponential(1 / bb, c):
                if x < T: times.append(x)
        k += 1
    x = np.array(times); return np.sort(x[x >= 0])


def vb(tau, b=50):
    """本章用的简易独立性诊断 V_b：连续 b 个 τ 之和的样本方差 / b（非标准名称；思想同间隔的离散指数 / 方差–时间图，Cox & Lewis 1966）。
    τ iid Exp(1) 时 m 个块和 iid Gamma(b,1)，(m−1)V_b 近似 χ²_{m−1}；V_b 与重标定计数的 Fano 因子渐近等价（不完全相同）。
    未考虑参数估计的影响（实测略保守）；结果对 b 敏感，应看多个 b。"""
    m = len(tau) // b; x = tau[:m * b].reshape(m, b).sum(1)
    return x.var(ddof=1) / b


def vb_range(N, b=50):
    m = N // b
    return stats.chi2.ppf(0.025, m - 1) / (m - 1), stats.chi2.ppf(0.975, m - 1) / (m - 1)


def ljung_box(x, h=20):
    """τ 的 Ljung–Box 检验（标准的独立性检验）：Q = N(N+2) Σ r_k²/(N−k) ~ χ²_h。"""
    x = np.asarray(x) - np.mean(x); N = len(x); d = np.sum(x * x)
    r = np.array([np.sum(x[k:] * x[:-k]) / d for k in range(1, h + 1)])
    Q = N * (N + 2) * np.sum(r ** 2 / (N - np.arange(1, h + 1)))
    return Q, stats.chi2.sf(Q, h)


t7b = hawkes_branch_2exp(0.2, 0.4, 2.0, 0.4, 0.02, 5000.0, rng, burn=1500.0)
th7b, _ = fit_mle(t7b, 5000.0)
tau7b = rescale(t7b, *th7b)
null_d = np.array([vb(rng.exponential(1, len(t7b))) for _ in range(2000)])
print(f"    核误设（真核 = 快核 n=0.4, β=2 + 慢核 n=0.4, β=0.02；{len(t7b)} 个事件；单指数核拟合）：n̂ = {th7b[1] / th7b[2]:.3f}，β̂ = {th7b[2]:.3f}")
print(f"      KS p = {stats.kstest(tau7b, 'expon').pvalue:.3f}；分块离散度 V_50 = {vb(tau7b):.2f}，"
      f"τ iid 时 V_50 的 95% 范围：2000 次蒙特卡洛 [{np.quantile(null_d, 0.025):.2f}, {np.quantile(null_d, 0.975):.2f}]，χ² 近似 [{vb_range(len(t7b))[0]:.2f}, {vb_range(len(t7b))[1]:.2f}]")
print("      V_b 对块大小 b 敏感：" + "，".join(f"b={b}: {vb(tau7b, b):.2f}" for b in [5, 10, 25, 50, 100, 200]) + "")
print(f"      标准对照：τ 的 Ljung–Box（20 阶）Q = {ljung_box(tau7b)[0]:.1f}，p = {ljung_box(tau7b)[1]:.2e}")
t7c = hawkes_branch(0.3, 0.6, 1.0, 7000.0, rng, burn=100.0); th7c, _ = fit_mle(t7c, 7000.0)
tau7c = rescale(t7c, *th7c)
print(f"      对照：单指数核数据（{len(t7c)} 个事件）用单指数核拟合，V_50 = {vb(tau7c):.2f}（χ² 范围 [{vb_range(len(t7c))[0]:.2f}, {vb_range(len(t7c))[1]:.2f}]），"
      f"KS p = {stats.kstest(tau7c, 'expon').pvalue:.3f}，Ljung–Box p = {ljung_box(tau7c)[1]:.3f}")
pk, pe = [], []
for _ in range(200):
    tt = hawkes_branch(0.3, 0.6, 1.0, 400.0, rng, burn=100.0)
    th_, _ = fit_mle(tt, 400.0, x0=[0.3, 0.5, 1.0])
    pk.append(stats.kstest(rescale(tt, 0.3, 0.6, 1.0), 'expon').pvalue); pe.append(stats.kstest(rescale(tt, *th_), 'expon').pvalue)
pk, pe = np.array(pk), np.array(pe)
print(f"    KS p 值的校准（200 次，T=400）：参数已知时 P(p<0.05) = {np.mean(pk < 0.05):.3f}、p 均值 {pk.mean():.3f}；参数用同一数据估计时 P(p<0.05) = {np.mean(pe < 0.05):.3f}、p 均值 {pe.mean():.3f}")

# ---------------------------------------------------------------- [8]
print("\n[8] 多元 Hawkes：两个交易所的成交（时间单位：秒）")
G = np.array([[0.3, 0.1], [0.5, 0.4]]); mu2 = np.array([0.5, 0.2]); be2 = 2.0
ev = np.linalg.eigvals(G)
Lam = np.linalg.solve(np.eye(2) - G, mu2)
print(f"    算例 4：G = [[0.3, 0.1], [0.5, 0.4]]（行 = 被激发方，列 = 激发方），特征值 {np.round(np.sort(ev.real)[::-1], 4)}，谱半径 {max(abs(ev)):.4f}")
print(f"      Λ = (I − G)⁻¹ μ = {np.round(Lam, 4)}；det(I − G) = {np.linalg.det(np.eye(2) - G):.4f}")


def mhawkes_branch(mu, G, beta, T, rng, burn):
    times, typ = [], []
    for k in range(len(mu)):
        m = rng.poisson(mu[k] * (T + burn)); times += list(rng.uniform(-burn, T, m)); typ += [k] * m
    i = 0
    while i < len(times):
        for k in range(len(mu)):
            c = rng.poisson(G[k, typ[i]])
            for x in times[i] + rng.exponential(1 / beta, c):
                if x < T: times.append(x); typ.append(k)
        i += 1
    times, typ = np.array(times), np.array(typ); keep = times >= 0; o = np.argsort(times[keep])
    return times[keep][o], typ[keep][o]


T8 = 4000.0
t8, k8 = mhawkes_branch(mu2, G, be2, T8, rng, burn=200.0)
print(f"      模拟 {T8:.0f} 秒：A 的平均强度 {np.mean(k8 == 0) * len(t8) / T8:.4f}，B 的 {np.mean(k8 == 1) * len(t8) / T8:.4f}（理论 {Lam[0]:.4f}, {Lam[1]:.4f}）")


def mloglik(p, t, k, T, beta):
    mu_ = p[:2]; a = p[2:6].reshape(2, 2)
    n = len(t); A = np.zeros((n, 2))
    for lag in range(1, n):
        d = t[lag:] - t[:-lag]; w = np.exp(-beta * d)
        if w.max() < 1e-15: break
        src = k[:-lag]
        for l in range(2):
            A[lag:, l] += w * (src == l)
    lam = mu_[k] + np.sum(a[k] * A, axis=1)
    if np.any(lam <= 0): return -np.inf
    comp = mu_.sum() * T + sum(a[kk, l] / beta * np.sum(1 - np.exp(-beta * (T - t[k == l]))) for kk in range(2) for l in range(2))
    return np.sum(np.log(lam)) - comp


r8 = optimize.minimize(lambda p: -mloglik(p, t8, k8, T8, be2), [0.3, 0.3, 0.5, 0.5, 0.5, 0.5], method="L-BFGS-B", bounds=[(1e-6, None)] * 2 + [(0, None)] * 4)
Gh = r8.x[2:6].reshape(2, 2) / be2
print(f"      MLE（β=2 已知）：μ̂ = {np.round(r8.x[:2], 3)}，Ĝ = {np.round(Gh, 3).tolist()}，谱半径 {max(abs(np.linalg.eigvals(Gh))):.3f}")
bins = np.arange(0, T8 + 1, 1.0)
cA = np.histogram(t8[k8 == 0], bins)[0]; cB = np.histogram(t8[k8 == 1], bins)[0]
cc = {L: np.corrcoef(cA[:len(cA) - L], cB[L:])[0, 1] if L >= 0 else np.corrcoef(cA[-L:], cB[:len(cB) + L])[0, 1] for L in [-2, -1, 0, 1, 2]}
print("      1 秒计数的交叉相关 corr(N_A(t), N_B(t+L))：" + "，".join(f"L={L:+d}: {v:.3f}" for L, v in cc.items()) + "")

# ---------------------------------------------------------------- [9]
print("\n[9] 组合：Hawkes + CUSUM，区分外生冲击与内生级联（一天 1440 分钟的强平事件）")
mu0, n0, b0, Tday = 0.125, 0.75, 1.0, 1440.0
rho = 1.3                                  # 冲击持续足够久后残差强度比趋于 1/n（见正文），所以备择取 1.3


def cusum_path(x):
    """S_k = max(0, S_{k-1} + x_k), S_0 = 0 的向量化写法：S_k = C_k − min(0, min_{j≤k} C_j)，C 为累积和。"""
    C = np.cumsum(x)
    return C - np.minimum(np.minimum.accumulate(C), 0.0)


def cusum_counts(t, lam0, rho, T):
    c = np.histogram(t, np.arange(0, T + 1, 1.0))[0]
    return cusum_path(c * np.log(rho) - (rho - 1) * lam0)


def cusum_tau(tau, rho):
    return cusum_path(np.log(rho) - (rho - 1) * np.asarray(tau))


lam0 = mu0 / (1 - n0)
mx_c = np.array([cusum_counts(np.sort(rng.uniform(0, Tday, rng.poisson(lam0 * Tday))), lam0, rho, Tday).max() for _ in range(4000)])
mx_t = np.array([cusum_tau(rng.exponential(1, rng.poisson(lam0 * Tday)), rho).max() for _ in range(4000)])
h_c, h_t = np.quantile(mx_c, 0.95), np.quantile(mx_t, 0.95)
rng_b = np.random.default_rng(99)                          # 对照：备择取 ρ = 2（单独的随机数流，不影响主流程）
h_t2 = np.quantile([cusum_tau(rng_b.exponential(1, rng_b.poisson(lam0 * Tday)), 2.0).max() for _ in range(4000)], 0.95)
print(f"    阈值校准（各自的零假设下每天误报 5%）：计数 CUSUM（泊松 λ0 = {lam0:.2f}/分钟）h = {h_c:.3f}；残差 CUSUM（τ iid Exp(1)）h = {h_t:.3f}；ρ = {rho}")
hist = hawkes_branch(mu0, n0, b0, 7 * Tday, rng, burn=200.0)
thc, _ = fit_mle(hist, 7 * Tday)
print(f"    用 7 天无冲击历史拟合背景 Hawkes：μ̂ = {thc[0]:.4f}，n̂ = {thc[1] / thc[2]:.3f}，β̂ = {thc[2]:.3f}（真值 0.125, 0.75, 1）")


def day(shock, rng):
    t = hawkes_branch(mu0, n0, b0, Tday, rng, burn=200.0)
    if shock > 0:
        imm = rng.uniform(720, 780, rng.poisson(shock * 60))
        extra = []
        for x in imm:                                    # 冲击期间多出来的移民，同样会自激
            fam = [x]; k = 0
            while k < len(fam):
                fam += list(fam[k] + rng.exponential(1 / b0, rng.poisson(n0))); k += 1
            extra += [f for f in fam if f < Tday]
        t = np.sort(np.concatenate([t, extra]))
    return t


res = {}
for shock in [0.0, 1.0]:
    fc, ft, dc, dt, nh, dt2 = [], [], [], [], [], []
    for r_ in range(200):
        t = day(shock, rng)
        pc = cusum_counts(t, lam0, rho, Tday); pt = cusum_tau(rescale(t, *thc), rho)
        fc.append(pc.max() >= h_c); ft.append(pt.max() >= h_t)
        if shock > 0:
            ac = np.argmax(pc >= h_c) if pc.max() >= h_c else -1
            at = t[np.argmax(pt >= h_t)] if pt.max() >= h_t else -1
            dc.append(720 <= ac <= 840); dt.append(720 <= at <= 840)
            p2 = cusum_tau(rescale(t, *thc), 2.0); dt2.append(p2.max() >= h_t2 and 720 <= t[np.argmax(p2 >= h_t2)] <= 840)
            if r_ < 15:
                th_, _ = fit_mle(t, Tday, x0=[0.1, 0.5, 1.0]); nh.append(th_[1] / th_[2])
    res[shock] = (np.mean(fc), np.mean(ft), np.mean(dc) if dc else None, np.mean(dt) if dt else None, np.mean(nh) if nh else None, np.mean(dt2) if dt2 else None)
print(f"    无冲击（只有内生级联）的 200 天：计数 CUSUM 报警天数比例 {res[0.0][0]:.3f}，残差 CUSUM {res[0.0][1]:.3f}（名义 0.05）")
print(f"    有外生冲击（720–780 分钟 μ 增加 1.0/分钟）的 200 天：计数 CUSUM 报警 {res[1.0][0]:.3f}（其中首报落在 720–840 的 {res[1.0][2]:.3f}），"
      f"残差 CUSUM 报警 {res[1.0][1]:.3f}（首报落在 720–840 的 {res[1.0][3]:.3f}；若备择取 ρ = 2，h = {h_t2:.3f}，只有 {res[1.0][5]:.3f}）")
print(f"    冲击日（前 15 天）用常数 μ 的 Hawkes 重新拟合：n̂ 均值 {res[1.0][4]:.3f}（背景真值 0.75）")
hist_c = np.concatenate([day(1.0, rng) + d * Tday for d in range(7)])           # 训练数据每天都混有一次冲击
thx, _ = fit_mle(hist_c, 7 * Tday, x0=[0.1, 0.5, 1.0])
det = []
for _ in range(200):
    t = day(1.0, rng); pt = cusum_tau(rescale(t, *thx), rho)
    det.append(pt.max() >= h_t and 720 <= t[np.argmax(pt >= h_t)] <= 840)
print(f"    掩蔽：若训练的 7 天每天都混有一次冲击，拟合得 μ̂ = {thx[0]:.4f}，n̂ = {thx[1] / thx[2]:.3f}，β̂ = {thx[2]:.3f}；冲击日在 720–840 内报警的比例降到 {np.mean(det):.3f}")

# 冲击开始后的残差强度比：N / Λ_模型（模型 = 无冲击的背景 Hawkes，取真参数），冲击持续 60 分钟，每组 150 次
rng_r = np.random.default_rng(404)
print("    冲击期间 N / Λ_模型（每组 150 次）：")
for n_, mu1 in [(0.75, 1.0), (0.75, 3.0), (0.95, 1.0)]:
    m0 = 0.5 * (1 - n_)                                    # 背景平均强度都取 0.5 次/分钟
    num = np.zeros(2); den = np.zeros(2)
    for _ in range(150):
        tb = hawkes_branch(m0, n_, 1.0, 300.0, rng_r, burn=300.0)
        ex = []
        for x in rng_r.uniform(200, 260, rng_r.poisson(mu1 * 60)):
            fam = [x]; k = 0
            while k < len(fam):
                fam += list(fam[k] + rng_r.exponential(1.0, rng_r.poisson(n_))); k += 1
            ex += [f for f in fam if f < 300]
        tt = np.sort(np.concatenate([tb, ex]))
        Lam = lambda u: m0 * u + n_ * np.sum(1 - np.exp(-(u - tt[tt < u])))
        for w, (a_, b_) in enumerate([(200, 205), (220, 260)]):
            num[w] += np.sum((tt >= a_) & (tt < b_)); den[w] += Lam(b_) - Lam(a_)
    r_ss = 1 / (1 - mu1 * (1 - n_) / (m0 + mu1))
    print(f"      n = {n_}，μ1 = {mu1:.0f}：前 5 分钟 {num[0] / den[0]:.2f}，第 20–60 分钟 {num[1] / den[1]:.2f}，稳态理论 {r_ss:.3f}，1/n = {1 / n_:.3f}")
